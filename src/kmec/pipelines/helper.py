"""공시·뉴스 도우미: 말 하나를 받아, 도구를 골라 쓰고, 한 일과 결과를 돌려준다 (docs/design.md 27번).

    python -m kmec.pipelines.helper "유상증자가 뭐야?"
    python -m kmec.pipelines.helper --fresh "삼성전자 뉴스 찾아줘"
    python -m kmec.pipelines.helper --demo "가나전자 공시 보여줘"

저장소 폴더에서 실행한다. 말로 묻는 화면도 이 파일을 쓴다.

누가 무엇을 하는가.
- 도구 고르기는 모델이 한다 (kmec.label.tool_picker). 모델이 하는 일은 이것뿐이다.
- 날짜, 종목, 사건의 종류는 말에 든 낱말로 읽는다 (kmec.domain.news_query). 모델에 묻지 않는다.
- 찾기, 분류, 설명은 도구가 한다. 답에 나오는 제목, 날짜, 분류, 설명은 모두 도구가 돌려준 것이다.
- 도구를 쓰지 않는 말의 답은 이 파일에 정해 둔 글이다.

가드레일(막아 두는 규칙).
- 모델이 넘기려던 글이 말에 없으면 버리고, 버렸다고 적는다.
- 조언을 묻는 말(오를지, 살지)과 관계없는 말에는 도구를 쓰지 않는다.
- 말 하나에 쓰는 도구 수에 상한이 있다 (configs/base.toml 의 [helper]).
- 자료를 바꾸지 않는다. 저장된 자료는 읽기만 하고, 새로 받은 뉴스는 저장하지 않는다.
- 새로 받아 찾기(--fresh)는 뉴스만 된다. 요청은 말 하나에 한 번이고 요청 수 상한 안에서만 보낸다.
  받지 못하면 그 까닭을 적고 저장된 자료에서 찾는다.

끝나는 값: 0 = 답했음, 2 = 실행할 수 없거나 모델에 묻지 못함.
"""
import argparse
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Protocol

from kmec.collect.http import HttpError, RequestBudgetSpent
from kmec.collect.news import NaverError, NewsSource
from kmec.domain.categories import CategorySet, InvalidCategories, load_categories
from kmec.domain.explanation_lookup import InvalidWord, WordLookup
from kmec.domain.explanations import InvalidExplanations
from kmec.domain.filing_query import FilingQuery
from kmec.domain.helper_tools import (
    ADVICE,
    ANSWERABLE,
    CLASSIFY_TITLE,
    EXPLAIN_WORD,
    FIND_FILINGS,
    FIND_NEWS,
    OFF_TOPIC,
    TOOL_NAMES,
    CheckedPick,
    Pick,
    ToolCall,
    checked_pick,
)
from kmec.domain.news_query import ChatWords, InvalidChatWords, NewsQuery, load_chat_words, read_query
from kmec.domain.result_row import ResultRow
from kmec.domain.settings import InvalidSettings, MissingSecret, Settings, find_config_dir, load_settings
from kmec.domain.stocks import InvalidStocks, Stock, load_stocks
from kmec.domain.tags import InvalidTags, TagSet, load_tags
from kmec.label.llm import InvalidPrompt
from kmec.label.rules import InvalidRules
from kmec.label.tool_picker import LlmToolPicker, UnreadablePick, load_pick_prompt
from kmec.pipelines import classify_title as title_tool
from kmec.pipelines import explain_word as word_tool
from kmec.pipelines import find_filings as filings_tool
from kmec.pipelines import find_news as news_tool
from kmec.pipelines.collect import make_news_client
from kmec.pipelines.fresh_news import FreshNewsFound, find_fresh_news
from kmec.pipelines.label_llm import STOPS, make_llm_client
from kmec.pipelines.row_text import row_lines
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.clock import kst_day
from kmec.store.db import SchemaMismatch

TAG = "[도우미]"
ANSWERED, NOT_ANSWERED = 0, 2
MAX_MESSAGE_CHARS = 200

# 답의 종류. 말의 종류(ANSWERABLE, ADVICE, OFF_TOPIC)에 둘을 더한다
NOT_UNDERSTOOD = "not_understood"   # 도구로 답할 말이라는데 고른 도구가 없다
MODEL_FAILED = "model_failed"       # 모델에 묻지 못했거나 모델의 답을 읽지 못했다

CAN_DO_TEXT = ("할 수 있는 일은 넷입니다: 뉴스 제목 찾기, 공시 찾기, 제목 분류, 낱말을 쉬운 말로 설명하기.\n"
               "이렇게 물어 보세요: \"삼성전자 뉴스 찾아줘\", \"어제 나온 배당 공시 있어?\", "
               "\"유상증자가 뭐야?\", \"'단일판매ㆍ공급계약체결' 이 제목 분류해줘\"")
FIXED_TEXTS = {
    ADVICE: "주가가 오를지 내릴지, 사고팔지, 좋은 소식인지 나쁜 소식인지는 답하지 않습니다. 도구를 쓰지 않았습니다.\n"
            + CAN_DO_TEXT,
    OFF_TOPIC: "공시나 뉴스를 묻는 말로 알아듣지 못해 도구를 쓰지 않았습니다.\n" + CAN_DO_TEXT,
    NOT_UNDERSTOOD: "무엇을 해 드릴지 알아듣지 못했습니다. 도구를 쓰지 않았습니다.\n" + CAN_DO_TEXT,
}
REAL_DATA, DEMO_DATA = "실제 자료", "견본 자료"


class InvalidMessage(ValueError):
    """받을 수 없는 말이다 (비었거나 너무 길다)."""


class ToolPicker(Protocol):
    """말 하나에 도구를 고르는 것."""

    def pick(self, message: str) -> Pick: ...


@dataclass(frozen=True, slots=True)
class ToolAnswer:
    """도구 하나를 쓴 결과."""
    call: ToolCall
    did: tuple[str, ...]                 # 한 일: 무엇을 어디에서 어떻게 찾았는지
    rows: tuple[ResultRow, ...] = ()     # 찾은 공시나 뉴스
    lookup: WordLookup | None = None                       # 쉬운 설명 도구가 찾은 것
    classified: title_tool.TitleClassified | None = None   # 제목 분류 도구가 분류한 것


@dataclass(frozen=True, slots=True)
class HelperAnswer:
    """말 하나에 대한 답."""
    message: str
    kind: str                            # ANSWERABLE, ADVICE, OFF_TOPIC, NOT_UNDERSTOOD, MODEL_FAILED
    heard: tuple[str, ...]               # 알아들은 것: 고른 도구, 버린 글, 쓰지 않은 도구
    text: str = ""                       # 도구를 쓰지 않았을 때의 답. 정해 둔 글이다
    tools: tuple[ToolAnswer, ...] = ()


def checked_message(written: str) -> str:
    """말을 한 줄로 다듬고, 받을 수 있는 길이인지 본다."""
    message = " ".join(written.split())
    if not message:
        raise InvalidMessage("하실 말을 적어 주세요")
    if len(message) > MAX_MESSAGE_CHARS:
        raise InvalidMessage(f"말은 {MAX_MESSAGE_CHARS}자까지입니다 (적은 말: {len(message)}자)")
    return message


def _quoted(text: str) -> str:
    return f"\"{text}\""


def _call_text(call: ToolCall) -> str:
    return f"{TOOL_NAMES[call.tool]}({call.text})" if call.text else TOOL_NAMES[call.tool]


def heard_lines(checked: CheckedPick, max_calls: int) -> tuple[str, ...]:
    """고른 것을 말로 적은 줄들. 버린 것도 숨기지 않고 적는다."""
    lines = ["고른 도구: " + (", ".join(_call_text(call) for call in checked.calls) or "없음")]
    for call in checked.unsaid_texts:
        lines.append(f"버린 글: {TOOL_NAMES[call.tool]}에 넘기려던 {_quoted(call.text)}. 말에 없는 글이라 쓰지 않았습니다.")
    if checked.unused_calls:
        reason = "도구를 쓰지 않는 말이라" if checked.kind != ANSWERABLE else f"말 하나에 도구는 {max_calls}개까지라"
        lines.append(f"쓰지 않은 도구: {', '.join(_call_text(call) for call in checked.unused_calls)}. {reason} 쓰지 않았습니다.")
    return tuple(lines)


def _days_text(query: NewsQuery) -> str:
    first, last = query.days.first, query.days.last
    return first.isoformat() if first == last else f"{first.isoformat()}~{last.isoformat()}"


@dataclass(slots=True)
class Helper:
    """공시·뉴스 도우미. 실행 한 번(화면에서는 말 한 번)에 하나를 연다."""
    settings: Settings
    picker: ToolPicker
    stocks: tuple[Stock, ...]
    tag_set: TagSet
    words: ChatWords
    categories: CategorySet
    fresh_news: NewsSource | None = None    # 새로 받아 찾을 곳. 없으면 저장된 자료에서만 찾는다
    dataset_name: str = REAL_DATA

    def answer(self, written: str, today: date) -> HelperAnswer:
        """말 하나에 답한다. 모델 쪽 문제는 오류로 올리지 않고 답에 담는다."""
        message = checked_message(written)
        try:
            pick = self.picker.pick(message)
        except (*STOPS, UnreadablePick) as error:
            return HelperAnswer(message, MODEL_FAILED, (), f"도구를 고르지 못했습니다: {error}")
        max_calls = self.settings.helper.max_tool_calls
        pick, not_companies = self._without_conditions_as_company(pick, today)
        checked = checked_pick(pick, message, max_calls)
        heard = heard_lines(checked, max_calls) + not_companies
        if checked.kind != ANSWERABLE:
            return HelperAnswer(message, checked.kind, heard, FIXED_TEXTS[checked.kind])
        if not checked.calls:
            return HelperAnswer(message, NOT_UNDERSTOOD, heard, FIXED_TEXTS[NOT_UNDERSTOOD])
        query = read_query(message, self.stocks, self.tag_set, self.words, today)
        runners = {FIND_NEWS: self._find_news, FIND_FILINGS: self._find_filings,
                   CLASSIFY_TITLE: self._classify_title, EXPLAIN_WORD: self._explain_word}
        return HelperAnswer(message, ANSWERABLE, heard,
                            tools=tuple(runners[call.tool](call, query) for call in checked.calls))

    def _without_conditions_as_company(self, pick: Pick, today: date) -> tuple[Pick, tuple[str, ...]]:
        """공시 찾기에 회사 이름으로 넘긴 글이 날짜나 사건의 종류 같은 조건 낱말뿐이면 그 글을 뺀다.

        예: "배당", "12월 16일". 그 조건은 말에서 따로 읽으므로 잃는 것이 없다. 뺀 글을 적은 줄을 함께 돌려준다.
        """
        if pick.kind != ANSWERABLE:
            return pick, ()
        calls, notes = [], []
        for call in pick.calls:
            if call.tool == FIND_FILINGS and call.text and not self._names_a_company(call.text, today):
                notes.append(f"버린 글: 공시 찾기에 넘기려던 {_quoted(call.text)}. 회사 이름이 아니라 "
                             "날짜나 사건의 종류 같은 조건이라, 회사 조건으로 쓰지 않았습니다.")
                call = ToolCall(FIND_FILINGS)
            calls.append(call)
        return Pick(pick.kind, tuple(calls)), tuple(dict.fromkeys(notes))    # 같은 글을 두 번 넘겼어도 한 번만 적는다

    def _names_a_company(self, text: str, today: date) -> bool:
        """글에서 조건 낱말(날짜, 사건의 종류, 태그)과 군말을 빼고도 남는 말이 있는가."""
        return bool(read_query(text, (), self.tag_set, self.words, today).rest)

    # ── 뉴스 찾기 ─────────────────────────────────────────────────────────────

    def _find_news(self, call: ToolCall, query: NewsQuery) -> ToolAnswer:
        did: list[str] = []
        search_words = call.text or " ".join(stock.query for stock in query.stocks)
        if self.fresh_news is not None and search_words:
            try:
                found = find_fresh_news(self.fresh_news, search_words, query.stocks, query.days,
                                        self.settings.helper.rows_shown)
                return ToolAnswer(call, tuple(self._fresh_news_lines(found, query)), found.rows)
            except (NaverError, HttpError, RequestBudgetSpent) as error:
                did.append(f"새로 받지 못했습니다 ({type(error).__name__}: {error}). 저장된 자료에서 찾습니다.")
        elif self.fresh_news is not None:
            did.append("네이버에 물을 말(종목 이름이나 주제 낱말)을 알아듣지 못해 새로 받지 않았습니다. 저장된 자료에서 찾습니다.")
        return self._find_stored_news(call, query, did)

    def _fresh_news_lines(self, found: FreshNewsFound, query: NewsQuery) -> list[str]:
        lines = [f"네이버 뉴스 검색에 {_quoted(found.search_words)}(으)로 한 번 물어, 새 기사부터 {found.received}건을 "
                 "받았습니다. 받은 것은 저장하지 않았습니다."]
        if found.stocks:
            names = ", ".join(stock.name for stock in found.stocks)
            lines.append(f"제목이 {names}을(를) 이름으로 부르는 기사만 남겼습니다: {found.naming_stock}건.")
        if found.days is not None:
            lines.append(f"날짜가 {_days_text(query)}인 기사만 남겼습니다.")
            if not found.reached_first_day:
                lines.append("받은 기사가 그 날짜까지 닿지 못했습니다. 더 있을 수 있지만 한 번에 받을 수 있는 것은 여기까지입니다.")
        unused = [name for name, wanted in (("태그", query.tags), ("사건의 종류", query.events)) if wanted]
        if unused:
            lines.append(f"새로 받은 기사에는 {'와 '.join(unused)}가 붙어 있지 않아, 그 조건으로는 거르지 않았습니다.")
        lines.append(f"조건에 맞는 제목은 {found.found_count}건입니다 (같은 제목은 한 번만 셈. 보여 주는 것 {len(found.rows)}건).")
        return lines

    def _find_stored_news(self, call: ToolCall, query: NewsQuery, did: list[str]) -> ToolAnswer:
        if not query.has_condition:
            did.append("저장된 뉴스에서 찾으려면 종목, 태그, 사건의 종류, 날짜 가운데 하나를 알아들어야 하는데, "
                       "말에서 찾지 못했습니다. 뉴스를 살피지 않았습니다.")
            return ToolAnswer(call, tuple(did))
        found = news_tool.find_news(self.settings, replace(query, rest=""), self.settings.helper.rows_shown)
        did += news_tool.summary_lines(found, self.categories, self.dataset_name)
        return ToolAnswer(call, tuple(did), found.rows)

    # ── 공시 찾기 ─────────────────────────────────────────────────────────────

    def _find_filings(self, call: ToolCall, query: NewsQuery) -> ToolAnswer:
        did = ["저장된 공시에서 찾았습니다. 공시는 아직 새로 받지 않습니다."]
        company = call.text or (query.stocks[0].name if query.stocks else "")
        first = last = None
        if query.days is not None:
            first = None if query.days.first == date.min else query.days.first
            last = None if query.days.last == date.max else query.days.last
        found = filings_tool.find_filings(self.settings, FilingQuery(company, first, last, query.events),
                                          self.settings.helper.rows_shown)
        did += filings_tool.summary_lines(found, self.categories, self.dataset_name)
        return ToolAnswer(call, tuple(did), found.rows)

    # ── 제목 분류, 쉬운 설명 ──────────────────────────────────────────────────

    def _classify_title(self, call: ToolCall, query: NewsQuery) -> ToolAnswer:
        if not call.text:
            return ToolAnswer(call, ("분류할 제목을 알아듣지 못했습니다. 제목을 따옴표 안에 적어 주세요.",))
        try:
            classified = title_tool.classify_title(self.settings, call.text)
        except title_tool.InvalidTitle as error:
            return ToolAnswer(call, (f"분류하지 못했습니다: {error}",))
        did = [f"적어 주신 제목 {_quoted(classified.title)}을(를) 규칙과 모델이 따로 분류했습니다. 저장하지 않았습니다."]
        agreement = title_tool.agreement_text(classified)
        return ToolAnswer(call, tuple(did + ([agreement] if agreement else [])), classified=classified)

    def _explain_word(self, call: ToolCall, query: NewsQuery) -> ToolAnswer:
        if not call.text:
            return ToolAnswer(call, ("어느 낱말을 물으시는지 알아듣지 못했습니다. 낱말 하나를 적어 주세요.",))
        dictionary = word_tool.open_dictionary(self.settings)
        try:
            lookup = dictionary.look_up(call.text)
        except InvalidWord as error:
            return ToolAnswer(call, (f"찾지 못했습니다: {error}",))
        did = (f"쉬운 설명 사전에서 {_quoted(lookup.word)}을(를) 찾았습니다. 설명은 모델이 쓰지 않습니다.",
               word_tool.found_text(lookup, self.categories))
        return ToolAnswer(call, did, lookup=lookup)


def open_helper(settings: Settings, *, fresh_news: NewsSource | None = None,
                dataset_name: str = REAL_DATA) -> Helper:
    """설정대로 도우미를 연다. 아직 모델에 묻지는 않는다."""
    categories = load_categories(settings.categories_file)
    picker = LlmToolPicker(make_llm_client(settings.llm, settings.helper.max_output_tokens),
                           load_pick_prompt(settings.helper_prompt_file, settings.helper.prompt_version))
    return Helper(settings, picker, tuple(load_stocks(settings.stocks_file)), load_tags(settings.tags_file),
                  load_chat_words(settings.chat_words_file, categories), categories, fresh_news, dataset_name)


def today_in_korea() -> date:
    return kst_day(datetime.now(timezone.utc))


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

def tool_answer_lines(answer: ToolAnswer, helper: Helper) -> list[str]:
    lines = [f"■ {_call_text(answer.call)}"] + [f"  한 일: {line}" for line in answer.did]
    for row in answer.rows:
        lines += row_lines(row)
    if answer.classified is not None:
        lines += title_tool.report_lines(answer.classified, asked_llm=True)
    if answer.lookup is not None and answer.lookup.explanation is not None:
        dictionary = word_tool.open_dictionary(helper.settings)
        lines += word_tool.explanation_lines(answer.lookup.category, answer.lookup.explanation,
                                             dictionary.explanations.sources_read_on)
        lines.append(word_tool.REWRITTEN_NOTE)
    return lines


def answer_lines(answer: HelperAnswer, helper: Helper) -> list[str]:
    lines = [f"말: {answer.message}"] + [f"알아들은 것: {line}" for line in answer.heard]
    lines += [f"답: {line}" for line in answer.text.splitlines()]
    for tool_answer in answer.tools:
        lines += tool_answer_lines(tool_answer, helper)
    return lines


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.helper",
        description="말 하나를 받아 도구(뉴스 찾기, 공시 찾기, 제목 분류, 쉬운 설명)를 골라 쓰고, 한 일과 결과를 보여 줍니다.")
    parser.add_argument("messages", nargs="+", metavar="말", help="하실 말. 여러 개를 적으면 차례로 답합니다")
    parser.add_argument("--today", type=date.fromisoformat, default=None, metavar="날짜",
                        help="\"어제\" 같은 말을 셀 때 오늘로 볼 날짜 (예: 2026-12-19). 적지 않으면 오늘")
    parser.add_argument("--fresh", action="store_true",
                        help="뉴스를 네이버에서 새로 받아 찾습니다 (말 하나에 요청 한 번. 저장하지 않음)")
    parser.add_argument("--demo", action="store_true", help="견본 자료에서 찾습니다")
    args = parser.parse_args(argv)
    if args.fresh and args.demo:
        parser.error("--fresh 와 --demo 는 함께 쓸 수 없습니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        fresh_news = make_news_client(settings, settings.helper.max_news_requests) if args.fresh else None
        helper = open_helper(settings.for_demo() if args.demo else settings, fresh_news=fresh_news,
                             dataset_name=DEMO_DATA if args.demo else REAL_DATA)
        answers = [helper.answer(message, args.today or today_in_korea()) for message in args.messages]
    except (InvalidSettings, InvalidCategories, InvalidStocks, InvalidTags, InvalidChatWords, InvalidPrompt,
            InvalidRules, InvalidExplanations, InvalidMessage, MissingSecret, SchemaMismatch, sqlite3.Error) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_ANSWERED
    for answer in answers:
        for line in answer_lines(answer, helper):
            print(f"{TAG} {line}")
    return NOT_ANSWERED if any(answer.kind == MODEL_FAILED for answer in answers) else ANSWERED


if __name__ == "__main__":
    sys.exit(main())
