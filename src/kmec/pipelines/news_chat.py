"""대화: 말하듯 적은 것에서 조건을 알아듣고, 저장된 뉴스 제목에서 조건에 모두 맞는 것을 찾아 답한다
(docs/design.md 23번).

    python -m kmec.pipelines.news_chat "삼성전자 HBM 수주 소식"
    python -m kmec.pipelines.news_chat "어제 태양광 뉴스"
    python -m kmec.pipelines.news_chat

저장소 폴더에서 실행한다. 실제 자료(data/)는 읽기만 하고, 주고받은 말을 어디에도 적어 두지 않는다.
실행 화면의 "대화"도 이 파일을 쓴다.

알아듣는 조건은 넷이다: 찾는 종목, 날짜, 태그, 사건의 종류 (kmec.domain.news_query).
- 먼저 말에 든 낱말로 알아듣는다. 여기까지는 LLM에 묻지 않는다.
- 낱말로 알아듣지 못하고 남은 말이 있으면, 그 말이 어느 태그를 가리키는지 LLM에 묻는다
  (상위 태그를 고르고, 그 아래 세부 태그를 고른다). LLM이 하는 일은 이것뿐이다.
- 뉴스 제목에 어떤 태그와 사건의 종류가 붙는지는 여기서 묻지 않는다. 미리 붙여 둔 것(tag_news, label_llm)을 읽는다.
- 답의 글은 LLM이 쓰지 않고, 이 파일에 정해 둔 문장으로 만든다.

가드레일(막아 두는 규칙).
- 알아들은 조건은 하나도 버리지 않는다. 조건에 모두 맞는 뉴스만 보여 준다. 없으면 0건이라고 답한다.
- 알아듣지 못한 말이 있으면, 그 말을 찾는 데 쓰지 않았다고 답에 적는다.
- 조건을 하나도 알아듣지 못했으면 알아듣지 못했다고 답한다. 뉴스를 살피지 않는다.
- 찾는 종목을 말했으면 제목이 그 회사를 이름으로 부르는 뉴스(직접 관련)만 본다.
- 태그나 사건의 종류로 찾는데 그것이 아직 붙지 않은 뉴스는, 살피지 못했다고 건수와 함께 말한다.
  "없었다"고 하지 않는다.
- 같은 제목은 한 번만 세고 한 번만 보여 준다.
- 제목에 회사 이름이 없는 뉴스(종목 미확인)에는 회사 이름을 붙여 보여 주지 않는다.
답에 들어가는 날짜, 회사, 제목은 저장된 문서에서만 온다.

끝나는 값: 0 = 답했음, 2 = Ollama 문제로 답하지 못했거나 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timezone

from kmec.domain.categories import CategorySet, InvalidCategories, load_categories
from kmec.domain.document import Document
from kmec.domain.news_query import (
    ChatWords,
    InvalidChatWords,
    NewsQuery,
    has_wanted_tag,
    load_chat_words,
    read_query,
)
from kmec.domain.relation import by_code, is_direct
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.stocks import RELATION_NAMES, UNKNOWN, InvalidStocks, Stock, load_stocks
from kmec.domain.tags import InvalidTags, Tag, TagSet, load_tags
from kmec.label.llm import InvalidPrompt, LlmClient, labeler_name
from kmec.label.tag_llm import Asking, TagPrompt, load_tag_prompt, pick_many_uppers_then_many_details, tagger_name
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.label_llm import STOPS, make_llm_client
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_ask import one_line, typed_lines
from kmec.store.clock import kst_day
from kmec.store.db import connect, iter_documents
from kmec.store.labels import labels_by_document
from kmec.store.news_tags import iter_tagged_documents

TAG = "[대화]"
TYPING_MARK = "말> "
ANSWERED, NOT_ANSWERED = 0, 2
NEWS_SHOWN_PER_REPLY = 20     # 답 하나에 보여 주는 제목의 수

# 답의 종류
NOT_UNDERSTOOD = "not_understood"   # 조건을 하나도 알아듣지 못했다
NO_NEWS = "no_news"                 # 저장된 뉴스가 없다
NOT_CHECKED = "not_checked"         # 조건을 살필 수 있는 뉴스가 하나도 없다 (태그나 사건의 종류가 붙지 않았다)
NO_MATCH = "no_match"               # 살핀 뉴스 가운데 조건에 모두 맞는 것이 없다
FOUND = "found"                     # 조건에 모두 맞는 뉴스를 찾았다


@dataclass(frozen=True, slots=True)
class Understood:
    """말 하나에서 알아들은 것."""
    query: NewsQuery
    tags_from_words: str = ""    # 낱말로는 알아듣지 못해 LLM에 물은 말. 그 말에서 나온 태그가 query.tags에 들어 있다
    not_understood: str = ""     # 끝내 알아듣지 못한 말. 찾는 데 쓰지 않는다


@dataclass(frozen=True, slots=True)
class Searched:
    """조건으로 저장된 뉴스를 살핀 결과."""
    stored: int                        # 저장된 뉴스 문서 수
    checked: int                       # 조건을 모두 살핀 문서 수
    without_tags: int                  # 태그가 붙지 않아 살피지 못한 문서 수
    without_event: int                 # 사건의 종류가 붙지 않아 살피지 못한 문서 수
    found: tuple[Document, ...]        # 조건에 모두 맞는 뉴스. 새 것부터, 같은 제목은 한 번만


@dataclass(frozen=True, slots=True)
class ShownNews:
    """답에 보여 주는 뉴스 한 줄."""
    pub_date: date
    company: str    # 제목에 회사 이름이 없는 뉴스면 회사 이름 대신 "(종목 미확인)"
    title: str

    def __str__(self) -> str:
        return f"{self.pub_date.isoformat()} {self.company} | {self.title}"


@dataclass(frozen=True, slots=True)
class ChatReply:
    message: str
    kind: str
    understood: Understood
    text: str
    found: tuple[ShownNews, ...] = ()  # 보여 줄 뉴스. NEWS_SHOWN_PER_REPLY 개까지
    found_count: int = 0               # 조건에 모두 맞는 제목의 수 (보여 주지 않은 것도 센다)
    checked: int = 0


# ── 알아듣기 ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Listener:
    """말에서 조건을 알아듣는 것."""
    stocks: tuple[Stock, ...]
    tag_set: TagSet
    words: ChatWords
    categories: CategorySet
    prompt: TagPrompt
    client: LlmClient

    def understand(self, message: str, today: date) -> Understood:
        query = read_query(message, self.stocks, self.tag_set, self.words, today)
        if not query.rest:
            return Understood(query)
        tags = pick_many_uppers_then_many_details(self.tag_set, Asking(self.client, self.prompt, query.rest))
        if not tags:
            return Understood(query, not_understood=query.rest)
        return Understood(replace(query, tags=query.tags | tags), tags_from_words=query.rest)


def open_listener(settings: Settings) -> Listener:
    """설정대로 알아듣는 것을 만든다. 아직 Ollama에 묻지는 않는다."""
    categories = load_categories(settings.categories_file)
    return Listener(tuple(load_stocks(settings.stocks_file)), load_tags(settings.tags_file),
                    load_chat_words(settings.chat_words_file, categories), categories,
                    load_tag_prompt(settings.tag_prompt_file, settings.tags.prompt_version),
                    make_llm_client(settings.llm))


# ── 찾기 ──────────────────────────────────────────────────────────────────────

def _of_wanted_stock_and_day(query: NewsQuery, document: Document, listed: Mapping[str, Stock]) -> bool:
    if query.stocks and not (document.stock_code in {stock.code for stock in query.stocks}
                             and is_direct(document, listed)):
        return False
    return query.days is None or document.pub_date in query.days


def search(query: NewsQuery, documents: Iterable[Document], listed: Mapping[str, Stock],
           tags_by_doc: Mapping[str, frozenset[Tag]], event_by_doc: Mapping[str, str]) -> Searched:
    """문서들 가운데 조건에 모두 맞는 것을 찾는다. documents는 새 것부터 온다."""
    stored = checked = without_tags = without_event = 0
    found: dict[str, Document] = {}      # 제목 → 그 제목의 가장 새 문서
    for document in documents:
        stored += 1
        if not _of_wanted_stock_and_day(query, document, listed):
            continue
        tags, event = tags_by_doc.get(document.doc_id), event_by_doc.get(document.doc_id)
        if query.tags and tags is None:
            without_tags += 1
            continue
        if query.events and event is None:
            without_event += 1
            continue
        checked += 1
        if query.tags and not has_wanted_tag(query.tags, tags):
            continue
        if query.events and event not in query.events:
            continue
        found.setdefault(document.title, document)
    return Searched(stored, checked, without_tags, without_event, tuple(found.values()))


def _when_published(document: Document) -> tuple:
    """새 것부터 늘어놓을 때 쓰는 값. 시각이 없는 문서는 그날의 맨 앞으로 본다."""
    return document.pub_date, document.pub_time or time.min, document.doc_id


def search_stored_news(settings: Settings, listener: Listener, query: NewsQuery) -> Searched:
    """저장된 뉴스를 읽어 조건으로 살핀다. DB가 없으면 만들지 않고 "뉴스 없음"으로 답한다."""
    if not settings.db_file.is_file():
        return Searched(0, 0, 0, 0, ())
    tagger = tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method, listener.tag_set)
    event_labeler = labeler_name(settings.llm.model, settings.llm.prompt_version)
    conn = connect(settings.db_file)
    try:
        documents = sorted(iter_documents(conn, NEWS_SOURCE), key=_when_published, reverse=True)
        tags_by_doc = {document.doc_id: tags
                       for document, tags in iter_tagged_documents(conn, NEWS_SOURCE, tagger)} if query.tags else {}
        labels = labels_by_document(conn, event_labeler, [d.doc_id for d in documents]) if query.events else {}
    finally:
        conn.close()
    event_by_doc = {doc_id: label.category for doc_id, label in labels.items()}
    return search(query, documents, by_code(listener.stocks), tags_by_doc, event_by_doc)


# ── 답 만들기 ─────────────────────────────────────────────────────────────────

def _quoted(text: str) -> str:
    return f"\"{text}\""


def conditions_text(understood: Understood, categories: CategorySet) -> str:
    """알아들은 조건을 한 줄로. 예: 종목 삼성전자 · 태그 반도체/HBM · 사건 수주·공급계약"""
    query, parts = understood.query, []
    if query.stocks:
        parts.append("종목 " + ", ".join(stock.name for stock in query.stocks))
    if query.days:
        first, last = query.days.first.isoformat(), query.days.last.isoformat()
        parts.append(f"날짜 {first}" if first == last else f"날짜 {first}~{last}")
    if query.tags:
        parts.append("태그 " + ", ".join(sorted(str(tag) for tag in query.tags)))
    if query.events:
        parts.append("사건 " + ", ".join(categories.get(key).name for key in query.events))
    return " · ".join(parts)


def _heard(understood: Understood, categories: CategorySet) -> list[str]:
    lines = [f"알아들은 조건: {conditions_text(understood, categories)}"]
    if understood.tags_from_words:
        lines.append(f"({_quoted(understood.tags_from_words)}는 낱말로 알아듣지 못해 모델에 물었고, 위의 태그로 알아들었습니다.)")
    if understood.not_understood:
        lines.append(f"알아듣지 못한 말: {_quoted(understood.not_understood)} — 이 말은 찾는 데 쓰지 않았습니다.")
    return lines


def _not_checked(searched: Searched) -> list[str]:
    lines = []
    if searched.without_tags:
        lines.append(f"태그가 아직 붙지 않아 살피지 못한 뉴스가 {searched.without_tags}건 있습니다 (tag_news 로 붙입니다).")
    if searched.without_event:
        lines.append(f"사건의 종류가 아직 붙지 않아 살피지 못한 뉴스가 {searched.without_event}건 있습니다 "
                     "(label_llm --source news 로 붙입니다).")
    return lines


def not_understood_reply(message: str, understood: Understood) -> ChatReply:
    text = ("무엇을 찾으시는지 알아듣지 못했습니다. 뉴스를 살피지 않았습니다.\n"
            "종목 이름, 태그(예: 반도체, HBM, 태양광), 사건의 종류(예: 수주, 배당), "
            "날짜(예: 어제, 12월 18일) 가운데 하나를 넣어 다시 말해 주세요.")
    return ChatReply(message, NOT_UNDERSTOOD, understood, text)


def shown_news(document: Document, listed: Mapping[str, Stock]) -> ShownNews:
    """제목에 회사 이름이 없는 뉴스에는 회사 이름을 붙이지 않는다. 누구의 기사인지 제목으로는 모르기 때문이다."""
    company = document.corp_name if is_direct(document, listed) else f"({RELATION_NAMES[UNKNOWN]})"
    return ShownNews(document.pub_date, company, document.title)


def searched_reply(message: str, understood: Understood, searched: Searched, listener: Listener) -> ChatReply:
    lines = _heard(understood, listener.categories)
    listed = by_code(listener.stocks)
    shown = tuple(shown_news(document, listed) for document in searched.found[:NEWS_SHOWN_PER_REPLY])
    if searched.stored == 0:
        kind = NO_NEWS
        lines.append("저장된 뉴스가 없습니다.")
    elif searched.checked == 0 and (searched.without_tags or searched.without_event):
        kind = NOT_CHECKED
        lines.append("조건을 살필 수 있는 뉴스가 없어 찾지 못했습니다. 없다는 뜻이 아닙니다.")
    elif not searched.found:
        kind = NO_MATCH
        lines.append(f"조건에 모두 맞는 뉴스가 없습니다 (0건). 살핀 뉴스는 {searched.checked}건입니다.")
    else:
        kind = FOUND
        more = f" 새 것부터 {len(shown)}건을 보여 드립니다." if len(shown) < len(searched.found) else ""
        lines.append(f"조건에 모두 맞는 뉴스는 {len(searched.found)}건입니다 "
                     f"(같은 제목은 한 번만 셌습니다. 살핀 뉴스 {searched.checked}건).{more}")
    lines += _not_checked(searched)
    return ChatReply(message, kind, understood, "\n".join(lines), shown, len(searched.found), searched.checked)


def reply_with(listener: Listener, settings: Settings, message: str, today: date) -> ChatReply:
    """말 하나에 답한다."""
    understood = listener.understand(message, today)
    if not understood.query.has_condition:
        return not_understood_reply(message, understood)
    searched = search_stored_news(settings, listener, understood.query)
    return searched_reply(message, understood, searched, listener)


@dataclass(frozen=True, slots=True)
class ChatResult:
    """실행 화면에 돌려주는 것."""
    model: str
    reply: ChatReply | None      # LLM 쪽 문제로 답하지 못했으면 None
    stop_reason: str | None      # 답하지 못한 이유. 답했으면 None


def _today() -> date:
    return kst_day(datetime.now(timezone.utc))


def chat(settings: Settings, message: str, *, today: Callable[[], date] = _today) -> ChatResult:
    """말 한 번에 답한다. 실행 화면이 쓴다.

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    try:
        return ChatResult(settings.llm.model, reply_with(open_listener(settings), settings, message, today()), None)
    except STOPS as error:
        return ChatResult(settings.llm.model, None, str(error))


# ── 명령 ──────────────────────────────────────────────────────────────────────

def run_news_chat(settings: Settings, messages: Iterable[str], today: date) -> int:
    """말을 차례로 받아 답을 실행 화면에 적는다. LLM 쪽 문제는 STOPS로 올린다."""
    listener = open_listener(settings)
    print(f"{TAG} 오늘 {today.isoformat()}, 모델 {listener.client.model} (낱말로 알아듣지 못한 말이 있을 때만 묻습니다)")
    print(f"{TAG} 찾을 수 있는 종목: {', '.join(stock.name for stock in listener.stocks)}")
    print(f"{TAG} 찾을 수 있는 태그(상위): {', '.join(listener.tag_set.upper_names)}")
    for message in messages:
        reply = reply_with(listener, settings, message, today)
        print(f"{TAG} 말: {reply.message}")
        for line in reply.text.splitlines():
            print(f"{TAG} 답: {line}")
        for news in reply.found:
            print(f"{TAG}   {news}")
    return ANSWERED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.news_chat",
        description="말하듯 적은 것에서 조건을 알아듣고, 저장된 뉴스 제목에서 조건에 모두 맞는 것을 찾아 답합니다.")
    parser.add_argument("messages", nargs="*", metavar="말",
                        help="하실 말. 적지 않으면 한 줄에 하나씩 받습니다 (빈 줄에서 끝남)")
    parser.add_argument("--today", type=date.fromisoformat, default=None, metavar="날짜",
                        help="\"어제\" 같은 말을 셀 때 오늘로 볼 날짜 (예: 2026-12-19). 적지 않으면 오늘")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    messages = [message for message in map(one_line, args.messages) if message] \
        or typed_lines(sys.stdin.readline, TYPING_MARK)
    try:
        settings = load_settings(find_config_dir())
        return run_news_chat(settings, messages, args.today or _today())
    except (InvalidSettings, InvalidStocks, InvalidTags, InvalidChatWords, InvalidCategories, InvalidPrompt) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_ANSWERED
    except STOPS as error:
        print(f"{TAG} 답하지 못함: {error}")
        return NOT_ANSWERED


if __name__ == "__main__":
    sys.exit(main())
