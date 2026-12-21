"""대화: 말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 그 테마의 것을 찾아 답한다 (docs/design.md 19번).

    python -m kmec.pipelines.theme_chat "햇빛으로 전기 만드는 회사 소식 있어?"
    python -m kmec.pipelines.theme_chat

저장소 폴더에서 실행한다. LLM 서버(Ollama)가 켜져 있어야 한다. 실제 자료(data/)는 읽기만 하고,
주고받은 말을 어디에도 적어 두지 않는다. 실행 화면의 "대화"도 이 파일을 쓴다.

LLM이 하는 일은 하나뿐이다: 말에서 찾는 테마를 알아듣기 (18번의 칸 고르기 물음).
뉴스 제목이 어느 테마인지는 여기서 묻지 않는다. 미리 붙여 둔 테마 라벨(label_theme)을 읽어,
저장된 뉴스 전부에서 찾는다. 답의 글은 LLM이 쓰지 않고, 이 파일에 정해 둔 문장으로 만든다.

가드레일(막아 두는 규칙). 아래 네 경우에는 찾은 척하지 않고 그대로 말한다.
- 무엇을 찾는지 알아듣지 못했다 → 알아듣지 못했다고 답한다. 뉴스를 살피지 않는다.
- 저장된 뉴스가 없다 → 없다고 답한다.
- 저장된 뉴스에 테마 라벨이 하나도 없다 → 살피지 못했다고 답한다. "없었다"고 하지 않는다.
- 테마 라벨이 붙은 뉴스 가운데 그 테마의 것이 없다 → 없다고 답한다.
테마 라벨이 아직 붙지 않은 뉴스가 섞여 있으면, 그 뉴스는 살피지 못했다고 건수와 함께 말한다.
답에 들어가는 회사, 날짜, 제목은 저장된 문서에서만 온다.

끝나는 값: 0 = 답했음, 2 = LLM 서버 문제로 답하지 못했거나 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from kmec.domain.document import Document
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.theme_traps import InvalidThemeTraps
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_ask import DEFAULT_TRAPS, ThemeAsker, one_line, open_asker, typed_lines
from kmec.pipelines.theme_traps import STOPS
from kmec.store.db import connect, count_documents
from kmec.store.theme_labels import count_theme_labels_by_bucket, latest_documents_in_bucket

TAG = "[대화]"
TYPING_MARK = "말> "
ANSWERED, NOT_ANSWERED = 0, 2
# 답 하나에 보여 주는 뉴스 수(최근 것부터). 찾은 것이 이보다 많으면 건수는 모두 말하고 이만큼만 보여 준다.
NEWS_SHOWN_PER_REPLY = 20

# 답의 종류. 앞의 넷이 가드레일이다.
NOT_UNDERSTOOD = "not_understood"   # 무엇을 찾는지 알아듣지 못했다
NO_NEWS = "no_news"                 # 저장된 뉴스가 없다
NOT_LABELED = "not_labeled"         # 저장된 뉴스에 테마 라벨이 하나도 없어 살피지 못했다
NO_MATCH = "no_match"               # 테마 라벨이 붙은 뉴스 가운데 그 테마의 것이 없다
FOUND = "found"                     # 그 테마의 뉴스를 찾았다


@dataclass(frozen=True, slots=True)
class ChatReply:
    """말 한 번에 대한 답."""
    message: str                   # 사용자가 적은 말
    kind: str                      # 답의 종류 (위 다섯 가지 가운데 하나)
    theme: str | None              # 알아들은 찾는 테마. 알아듣지 못했으면 None
    looked: int                    # 살펴본 뉴스 수 (테마 라벨이 붙어 있는 뉴스)
    found_count: int               # 그 가운데 찾는 테마의 뉴스 수
    found: tuple[Document, ...]    # 보여 주는 뉴스 (최근 것부터 NEWS_SHOWN_PER_REPLY건까지)
    text: str                      # 답의 글. 정해 둔 문장으로 만든 것이다


@dataclass(frozen=True, slots=True)
class StoredNews:
    """저장된 뉴스에서, 찾는 테마 하나를 두고 읽은 것."""
    stored: int                           # 저장된 뉴스 수
    labeled: int                          # 그 가운데 테마 라벨이 붙어 있는 수
    found_count: int                      # 그 가운데 찾는 테마의 칸으로 간 수
    latest_found: tuple[Document, ...]    # 찾는 테마의 뉴스, 최근 것부터 NEWS_SHOWN_PER_REPLY건까지

    @property
    def unlabeled(self) -> int:
        return self.stored - self.labeled


# ── 답의 글 ───────────────────────────────────────────────────────────────────
# 답의 글에서는 "테마 라벨이 붙은"을 "테마별로 나눠 둔"이라고 풀어 적는다. 읽는 사람이 처음 보는 말이기 때문이다.

def _heard(theme: str) -> str:
    return f'"{theme}" 이야기를 찾으시는군요.'


def _looked(news: StoredNews) -> str:
    """어디까지 살폈는지를 적은 글."""
    if news.unlabeled == 0:
        return f"저장된 뉴스 {news.stored}건을 모두"
    return f"저장된 뉴스 {news.stored}건 가운데 테마별로 나눠 둔 {news.labeled}건을"


def _not_looked(news: StoredNews) -> str:
    """살피지 못한 뉴스가 있으면 그렇다고 적은 글. 없으면 빈 글."""
    return f" 아직 나눠 두지 않은 {news.unlabeled}건은 살피지 못했습니다." if news.unlabeled else ""


def not_understood_reply(message: str, themes: Sequence[str]) -> ChatReply:
    text = f"무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 {', '.join(themes)}입니다."
    return ChatReply(message, NOT_UNDERSTOOD, None, 0, 0, (), text)


def no_news_reply(message: str, theme: str) -> ChatReply:
    text = f"{_heard(theme)} 저장된 뉴스가 없어서 알려 드릴 것이 없습니다."
    return ChatReply(message, NO_NEWS, theme, 0, 0, (), text)


def not_labeled_reply(message: str, theme: str, news: StoredNews) -> ChatReply:
    text = f"{_heard(theme)} 저장된 뉴스 {news.stored}건을 아직 테마별로 나눠 두지 않아서 살피지 못했습니다."
    return ChatReply(message, NOT_LABELED, theme, 0, 0, (), text)


def searched_reply(message: str, theme: str, news: StoredNews) -> ChatReply:
    """테마 라벨이 붙은 뉴스를 살펴본 뒤의 답. 찾은 것이 없으면 없다고 적는다."""
    if news.found_count == 0:
        text = f'{_heard(theme)} {_looked(news)} 살폈지만 "{theme}" 뉴스는 없었습니다.{_not_looked(news)}'
        return ChatReply(message, NO_MATCH, theme, news.labeled, 0, (), text)
    text = f"{_heard(theme)} {_looked(news)} 살펴 {news.found_count}건을 찾았습니다."
    if news.found_count > len(news.latest_found):
        text += f" 최근 {len(news.latest_found)}건만 보여 드립니다."
    return ChatReply(message, FOUND, theme, news.labeled, news.found_count, news.latest_found,
                     text + _not_looked(news))


# ── 답하기 ────────────────────────────────────────────────────────────────────

def read_stored_news(settings: Settings, listener: ThemeAsker, theme: str) -> StoredNews:
    """저장된 뉴스와, 거기에 붙어 있는 테마 라벨을 읽는다. DB가 없으면 만들지 않고 "뉴스 없음"으로 답한다.

    읽는 테마 라벨은 지금 묻는 조건(같은 묶음, 같은 라벨러)으로 붙인 것뿐이다.
    """
    if not settings.db_file.is_file():
        return StoredNews(0, 0, 0, ())
    theme_group, labeler = listener.theme_group, listener.labeler
    conn = connect(settings.db_file)
    try:
        by_bucket = count_theme_labels_by_bucket(conn, theme_group, labeler, NEWS_SOURCE)
        latest_found = latest_documents_in_bucket(conn, theme_group, labeler, NEWS_SOURCE, theme,
                                                  NEWS_SHOWN_PER_REPLY)
        return StoredNews(count_documents(conn, NEWS_SOURCE), sum(by_bucket.values()),
                          by_bucket.get(theme, 0), tuple(latest_found))
    finally:
        conn.close()


def understood_theme(listener: ThemeAsker, message: str) -> str | None:
    """말에서 알아들은 찾는 테마. "관계없음"을 골랐거나 답을 읽지 못했으면 None."""
    bucket = listener.answer(message).bucket
    return bucket if bucket in listener.choices.themes else None


def reply_with(listener: ThemeAsker, settings: Settings, message: str) -> ChatReply:
    """말 한 번에 답한다. 가드레일에 걸리면 거기서 끝낸다."""
    theme = understood_theme(listener, message)
    if theme is None:
        return not_understood_reply(message, listener.choices.themes)
    news = read_stored_news(settings, listener, theme)
    if news.stored == 0:
        return no_news_reply(message, theme)
    if news.labeled == 0:
        return not_labeled_reply(message, theme, news)
    return searched_reply(message, theme, news)


@dataclass(frozen=True, slots=True)
class ChatResult:
    """실행 화면에 돌려주는 것."""
    model: str
    reply: ChatReply | None      # LLM 쪽 문제로 답하지 못했으면 None
    stop_reason: str | None      # 답하지 못한 이유. 답했으면 None


def chat(settings: Settings, message: str, *, traps_number: int = DEFAULT_TRAPS) -> ChatResult:
    """말 한 번에 답한다. 실행 화면이 쓴다.

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    try:
        listener = open_asker(settings, traps_number=traps_number)
        return ChatResult(settings.llm.model, reply_with(listener, settings, message), None)
    except STOPS as error:
        return ChatResult(settings.llm.model, None, str(error))


# ── 명령 ──────────────────────────────────────────────────────────────────────

def news_line(document: Document) -> str:
    return f"{document.pub_date.isoformat()} {document.corp_name} | {document.title}"


def run_theme_chat(settings: Settings, messages: Iterable[str], *, traps_number: int) -> int:
    """말을 차례로 받아 답을 실행 화면에 적는다. LLM 쪽 문제는 STOPS로 올린다."""
    listener = open_asker(settings, traps_number=traps_number)
    print(f"{TAG} 모델 {listener.client.model}, 찾을 수 있는 테마: {', '.join(listener.choices.themes)}")
    for message in messages:
        reply = reply_with(listener, settings, message)
        print(f"{TAG} 말: {reply.message}")
        print(f"{TAG} 답: {reply.text}")
        for document in reply.found:
            print(f"{TAG}   {news_line(document)}")
    return ANSWERED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.theme_chat",
        description="말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 그 테마의 것을 찾아 답합니다.")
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
    except (InvalidSettings, InvalidThemeTraps) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_ANSWERED
    except STOPS as error:
        print(f"{TAG} 답하지 못함: {error}")
        return NOT_ANSWERED


if __name__ == "__main__":
    sys.exit(main())
