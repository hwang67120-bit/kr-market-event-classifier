"""대화: 말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 찾는 종목과 찾는 테마의 것을 찾아 답한다
(docs/design.md 19번).

    python -m kmec.pipelines.theme_chat "햇빛으로 전기 만드는 회사 소식 있어?"
    python -m kmec.pipelines.theme_chat "삼성전자 뉴스 알려줘"
    python -m kmec.pipelines.theme_chat

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 한다. 실제 자료(data/)는 읽기만 하고,
주고받은 말을 어디에도 적어 두지 않는다.

말에서 알아듣는 것은 둘이다.
- 찾는 종목: 종목 목록(configs/stocks.toml)의 이름이 말에 있는지 코드가 본다. LLM에 묻지 않는다.
- 찾는 테마: 종목 이름을 뺀 나머지 말을 LLM에 묻는다 (18번의 칸 고르기 물음). LLM이 하는 일은 이것뿐이다.
  종목 이름을 빼고 묻는 까닭: 이름이 든 채로 물으면 LLM이 회사 이름만 보고 테마를 고르는 일이 있었다.
뉴스 제목이 어느 테마인지는 여기서 묻지 않는다. 미리 붙여 둔 테마 라벨과 테마 확인(label_theme)을 읽어,
저장된 뉴스 전부에서 찾는다. 답의 글은 LLM이 쓰지 않고, 이 파일에 정해 둔 문장으로 만든다.
그 테마의 뉴스로 보여 주는 것은 그 테마의 칸으로 갔고 테마 확인에서 확인된 뉴스뿐이다 (docs/design.md 22번).

가드레일(막아 두는 규칙). 아래 경우에는 찾은 척하지 않고 그대로 말한다.
- 찾는 종목도 찾는 테마도 알아듣지 못했다 → 알아듣지 못했다고 답한다. 뉴스를 살피지 않는다.
- 저장된 뉴스가 없다 → 없다고 답한다.
- 찾는 종목의 뉴스가 없다 → 없다고 답한다.
- 테마를 찾는데 살필 뉴스 가운데 테마별로 다 나눠 둔 것이 하나도 없다 → 살피지 못했다고 답한다. "없었다"고 하지 않는다.
- 테마별로 다 나눠 둔 뉴스 가운데 그 테마의 것이 없다 → 없다고 답한다.
"테마별로 다 나눠 둔 뉴스"는 테마 라벨이 붙었고, 테마 칸으로 간 것은 테마 확인까지 받은 뉴스다.
테마 라벨이 아직 붙지 않은 뉴스나, 테마 칸으로 갔는데 테마 확인을 아직 받지 않은 뉴스가 섞여 있으면,
그 뉴스는 살피지 못했다고 건수와 함께 말한다.
종목만 찾을 때는 테마 라벨을 읽지 않는다. 뉴스는 받을 때 이미 종목별로 저장되어 있다.
답에 들어가는 회사, 날짜, 제목은 저장된 문서에서만 온다.

끝나는 값: 0 = 답했음, 2 = Ollama 문제로 답하지 못했거나 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from kmec.domain.document import Document
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.stocks import InvalidStocks, Stock, find_named_stocks, load_stocks
from kmec.domain.theme_traps import InvalidThemeTraps
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_ask import (
    DEFAULT_TRAPS,
    ThemeAsker,
    configured_confirmer,
    one_line,
    open_asker,
    typed_lines,
)
from kmec.pipelines.theme_traps import STOPS
from kmec.store.db import connect, count_documents, latest_documents
from kmec.store.theme_confirmations import (
    count_confirmed_in_bucket,
    count_settled_documents,
    latest_confirmed_in_bucket,
)

TAG = "[대화]"
TYPING_MARK = "말> "
ANSWERED, NOT_ANSWERED = 0, 2
# 답 하나에 보여 주는 뉴스 수(최근 것부터). 찾은 것이 이보다 많으면 건수는 모두 말하고 이만큼만 보여 준다.
NEWS_SHOWN_PER_REPLY = 20

# 답의 종류. 앞의 넷이 가드레일이다.
NOT_UNDERSTOOD = "not_understood"   # 무엇을 찾는지 알아듣지 못했다
NO_NEWS = "no_news"                 # 저장된 뉴스가 없다
NOT_LABELED = "not_labeled"         # 살필 뉴스 가운데 테마별로 다 나눠 둔 것이 하나도 없어 살피지 못했다
NO_MATCH = "no_match"               # 살펴본 뉴스 가운데 찾는 것이 없다
FOUND = "found"                     # 찾는 뉴스를 찾았다


@dataclass(frozen=True, slots=True)
class Wanted:
    """말에서 알아들은, 찾는 것. 둘 다 없으면 알아듣지 못한 것이다."""
    stocks: tuple[Stock, ...]   # 찾는 종목. 말에 종목 이름이 없으면 비어 있다
    theme: str | None           # 찾는 테마. 알아듣지 못했으면 None

    @property
    def stock_names(self) -> tuple[str, ...]:
        return tuple(stock.name for stock in self.stocks)

    @property
    def stock_codes(self) -> tuple[str, ...]:
        return tuple(stock.code for stock in self.stocks)


@dataclass(frozen=True, slots=True)
class ChatReply:
    """말 한 번에 대한 답."""
    message: str                   # 사용자가 적은 말
    kind: str                      # 답의 종류 (위 다섯 가지 가운데 하나)
    stocks: tuple[str, ...]        # 알아들은 찾는 종목의 이름. 말에 종목 이름이 없으면 비어 있다
    theme: str | None              # 알아들은 찾는 테마. 알아듣지 못했으면 None
    looked: int                    # 살펴본 뉴스 수
    found_count: int               # 그 가운데 찾는 뉴스 수
    found: tuple[Document, ...]    # 보여 주는 뉴스 (최근 것부터 NEWS_SHOWN_PER_REPLY건까지)
    text: str                      # 답의 글. 정해 둔 문장으로 만든 것이다


@dataclass(frozen=True, slots=True)
class StoredNews:
    """저장된 뉴스에서, 찾는 것을 두고 읽은 것.

    살필 뉴스(to_look): 테마를 찾을 때는 찾는 종목의 뉴스(종목을 찾지 않으면 전부)이고,
    종목만 찾을 때는 저장된 뉴스 전부다.
    """
    stored: int                           # 저장된 뉴스 수
    to_look: int                          # 그 가운데 살필 뉴스 수
    looked: int                           # 그 가운데 살펴본 수. 테마를 찾을 때는 테마별로 다 나눠 둔 것만 살핀다
    found_count: int                      # 그 가운데 찾는 뉴스 수
    latest_found: tuple[Document, ...]    # 찾는 뉴스, 최근 것부터 NEWS_SHOWN_PER_REPLY건까지

    @property
    def not_looked(self) -> int:
        return self.to_look - self.looked


# ── 답의 글 ───────────────────────────────────────────────────────────────────
# 답의 글에서는 "테마 라벨이 붙고, 테마 칸으로 간 것은 테마 확인까지 받은"을 "테마별로 나눠 둔"이라고 풀어 적는다.
# 읽는 사람이 처음 보는 말이기 때문이다.

def _quoted(names: Sequence[str]) -> str:
    return ", ".join(f'"{name}"' for name in names)


def _heard(wanted: Wanted) -> str:
    """알아들은 것을 되짚는 글."""
    stocks = _quoted(wanted.stock_names)
    if wanted.theme is None:
        return f"{stocks} 뉴스를 찾으시는군요."
    if not wanted.stocks:
        return f'"{wanted.theme}" 이야기를 찾으시는군요.'
    return f'{stocks}의 "{wanted.theme}" 이야기를 찾으시는군요.'


def _sought(wanted: Wanted) -> str:
    """살펴본 뉴스에서 찾는 것의 이름: 테마를 찾으면 그 테마, 종목만 찾으면 그 종목들."""
    return f'"{wanted.theme}"' if wanted.theme else _quoted(wanted.stock_names)


def _news_to_look(wanted: Wanted, news: StoredNews) -> str:
    """살필 뉴스가 무엇이고 몇 건인지 적은 글."""
    whose = f"{_quoted(wanted.stock_names)} 뉴스" if wanted.stocks and wanted.theme else "저장된 뉴스"
    return f"{whose} {news.to_look}건"


def _looked(wanted: Wanted, news: StoredNews) -> str:
    """어디까지 살폈는지를 적은 글."""
    if news.not_looked == 0:
        return f"{_news_to_look(wanted, news)}을 모두"
    return f"{_news_to_look(wanted, news)} 가운데 테마별로 나눠 둔 {news.looked}건을"


def _not_looked(news: StoredNews) -> str:
    """살피지 못한 뉴스가 있으면 그렇다고 적은 글. 없으면 빈 글."""
    return f" 아직 나눠 두지 않은 {news.not_looked}건은 살피지 못했습니다." if news.not_looked else ""


def _reply(message: str, kind: str, wanted: Wanted, text: str, *, looked: int = 0, found_count: int = 0,
           found: tuple[Document, ...] = ()) -> ChatReply:
    return ChatReply(message, kind, wanted.stock_names, wanted.theme, looked, found_count, found, text)


def not_understood_reply(message: str, themes: Sequence[str], stocks: Sequence[Stock]) -> ChatReply:
    text = (f"무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 {', '.join(themes)}입니다. "
            f"종목은 이름을 적으면 찾습니다: {', '.join(stock.name for stock in stocks)}.")
    return _reply(message, NOT_UNDERSTOOD, Wanted((), None), text)


def no_news_reply(message: str, wanted: Wanted) -> ChatReply:
    return _reply(message, NO_NEWS, wanted, f"{_heard(wanted)} 저장된 뉴스가 없어서 알려 드릴 것이 없습니다.")


def no_news_of_stocks_reply(message: str, wanted: Wanted, news: StoredNews) -> ChatReply:
    """찾는 종목의 뉴스가 한 건도 저장되어 있지 않을 때의 답."""
    text = (f"{_heard(wanted)} 저장된 뉴스 {news.stored}건을 모두 살폈지만 "
            f"{_quoted(wanted.stock_names)} 뉴스는 없었습니다.")
    return _reply(message, NO_MATCH, wanted, text, looked=news.stored)


def not_labeled_reply(message: str, wanted: Wanted, news: StoredNews) -> ChatReply:
    text = f"{_heard(wanted)} {_news_to_look(wanted, news)}을 아직 테마별로 나눠 두지 않아서 살피지 못했습니다."
    return _reply(message, NOT_LABELED, wanted, text)


def searched_reply(message: str, wanted: Wanted, news: StoredNews) -> ChatReply:
    """뉴스를 살펴본 뒤의 답. 찾은 것이 없으면 없다고 적는다."""
    if news.found_count == 0:
        text = (f"{_heard(wanted)} {_looked(wanted, news)} 살폈지만 {_sought(wanted)} 뉴스는 없었습니다."
                f"{_not_looked(news)}")
        return _reply(message, NO_MATCH, wanted, text, looked=news.looked)
    text = f"{_heard(wanted)} {_looked(wanted, news)} 살펴 {news.found_count}건을 찾았습니다."
    if news.found_count > len(news.latest_found):
        text += f" 최근 {len(news.latest_found)}건만 보여 드립니다."
    return _reply(message, FOUND, wanted, text + _not_looked(news), looked=news.looked,
                  found_count=news.found_count, found=news.latest_found)


# ── 알아듣기 ──────────────────────────────────────────────────────────────────

def understood_theme(listener: ThemeAsker, words: str) -> str | None:
    """말에서 알아들은 찾는 테마. "관계없음"을 골랐거나 답을 읽지 못했으면 None."""
    bucket = listener.answer(words).bucket
    return bucket if bucket in listener.choices.themes else None


def understood(listener: ThemeAsker, stocks: Sequence[Stock], message: str) -> Wanted:
    """말에서 찾는 종목과 찾는 테마를 알아듣는다.

    종목 이름이 있으면 그 이름들을 뺀 나머지 말로 테마를 묻는다. 나머지에 글자가 없으면 묻지 않는다.
    """
    named = find_named_stocks(stocks, message)
    words = named.rest if named.stocks else message
    has_words = any(letter.isalnum() for letter in words)
    return Wanted(named.stocks, understood_theme(listener, words) if has_words else None)


# ── 저장된 뉴스 읽기 ──────────────────────────────────────────────────────────

def read_stored_news(settings: Settings, listener: ThemeAsker, wanted: Wanted) -> StoredNews:
    """저장된 뉴스에서 찾는 것을 읽는다. DB가 없으면 만들지 않고 "뉴스 없음"으로 답한다.

    읽는 테마 라벨과 테마 확인은 지금 설정(같은 묶음, 같은 라벨러, 같은 확인하는 모델)으로 붙인 것뿐이다.
    """
    if not settings.db_file.is_file():
        return StoredNews(0, 0, 0, 0, ())
    conn = connect(settings.db_file)
    try:
        stored = count_documents(conn, NEWS_SOURCE)
        of_stocks = count_documents(conn, NEWS_SOURCE, wanted.stock_codes)
        if wanted.theme is None:
            latest = latest_documents(conn, NEWS_SOURCE, NEWS_SHOWN_PER_REPLY, wanted.stock_codes)
            return StoredNews(stored, stored, stored, of_stocks, tuple(latest))
        confirmations_of = (listener.theme_group, listener.labeler, configured_confirmer(settings), NEWS_SOURCE)
        settled = count_settled_documents(conn, *confirmations_of, wanted.stock_codes)
        confirmed = count_confirmed_in_bucket(conn, *confirmations_of, wanted.theme, wanted.stock_codes)
        latest = latest_confirmed_in_bucket(conn, *confirmations_of, wanted.theme, NEWS_SHOWN_PER_REPLY,
                                            wanted.stock_codes)
        return StoredNews(stored, of_stocks, settled, confirmed, tuple(latest))
    finally:
        conn.close()


# ── 답하기 ────────────────────────────────────────────────────────────────────

def reply_with(listener: ThemeAsker, stocks: Sequence[Stock], settings: Settings, message: str) -> ChatReply:
    """말 한 번에 답한다. 가드레일에 걸리면 거기서 끝낸다."""
    wanted = understood(listener, stocks, message)
    if not wanted.stocks and wanted.theme is None:
        return not_understood_reply(message, listener.choices.themes, stocks)
    news = read_stored_news(settings, listener, wanted)
    if news.stored == 0:
        return no_news_reply(message, wanted)
    if news.to_look == 0:
        return no_news_of_stocks_reply(message, wanted, news)
    if news.looked == 0:
        return not_labeled_reply(message, wanted, news)
    return searched_reply(message, wanted, news)


@dataclass(frozen=True, slots=True)
class ChatResult:
    """말 한 번에 대한 결과. 답하지 못했으면 그 이유가 들어 있다."""
    model: str
    reply: ChatReply | None      # LLM 쪽 문제로 답하지 못했으면 None
    stop_reason: str | None      # 답하지 못한 이유. 답했으면 None


def chat(settings: Settings, message: str, *, traps_number: int = DEFAULT_TRAPS) -> ChatResult:
    """말 한 번에 답한다. 지운 옛 화면이 쓰던 것이고, 지금은 시험만 부른다 (명령은 run_theme_chat을 쓴다).

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    stocks = load_stocks(settings.stocks_file)
    try:
        listener = open_asker(settings, traps_number=traps_number)
        return ChatResult(settings.llm.model, reply_with(listener, stocks, settings, message), None)
    except STOPS as error:
        return ChatResult(settings.llm.model, None, str(error))


# ── 명령 ──────────────────────────────────────────────────────────────────────

def news_line(document: Document) -> str:
    return f"{document.pub_date.isoformat()} {document.corp_name} | {document.title}"


def run_theme_chat(settings: Settings, messages: Iterable[str], *, traps_number: int) -> int:
    """말을 차례로 받아 답을 실행 화면에 적는다. LLM 쪽 문제는 STOPS로 올린다."""
    stocks = load_stocks(settings.stocks_file)
    listener = open_asker(settings, traps_number=traps_number)
    print(f"{TAG} 모델 {listener.client.model}, 찾을 수 있는 테마: {', '.join(listener.choices.themes)}")
    print(f"{TAG} 찾을 수 있는 종목: {', '.join(stock.name for stock in stocks)}")
    for message in messages:
        reply = reply_with(listener, stocks, settings, message)
        print(f"{TAG} 말: {reply.message}")
        print(f"{TAG} 답: {reply.text}")
        for document in reply.found:
            print(f"{TAG}   {news_line(document)}")
    return ANSWERED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.theme_chat",
        description="말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 찾는 종목과 찾는 테마의 것을 찾아 답합니다.")
    parser.add_argument("messages", nargs="*", metavar="말",
                        help="하실 말. 적지 않으면 한 줄에 하나씩 받습니다 (빈 줄에서 끝남)")
    parser.add_argument("--traps", type=int, default=DEFAULT_TRAPS, metavar="번호",
                        help=f"테마를 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml, 기본 {DEFAULT_TRAPS})")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    messages = [message for message in map(one_line, args.messages) if message] \
        or typed_lines(sys.stdin.readline, TYPING_MARK)
    try:
        return run_theme_chat(settings, messages, traps_number=args.traps)
    except (InvalidSettings, InvalidThemeTraps, InvalidStocks) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_ANSWERED
    except STOPS as error:
        print(f"{TAG} 답하지 못함: {error}")
        return NOT_ANSWERED


if __name__ == "__main__":
    sys.exit(main())
