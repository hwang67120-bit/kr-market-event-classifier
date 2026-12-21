"""대화: 말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 그 테마의 것을 찾아 답한다 (docs/design.md 19번).

    python -m kmec.pipelines.theme_chat "햇빛으로 전기 만드는 회사 소식 있어?"
    python -m kmec.pipelines.theme_chat

저장소 폴더에서 실행한다. LLM 서버(Ollama)가 켜져 있어야 한다. 실제 자료(data/)는 읽기만 하고,
주고받은 말을 어디에도 적어 두지 않는다. 실행 화면의 "대화"도 이 파일을 쓴다.

LLM이 하는 일은 둘뿐이다: 말에서 찾는 테마를 알아듣기, 저장된 뉴스 제목이 그 테마인지 가르기.
둘 다 칸 고르기 물음(18번)이다. 답의 글은 LLM이 쓰지 않고, 이 파일에 정해 둔 문장으로 만든다.

가드레일(막아 두는 규칙). 아래 세 경우에는 찾은 척하지 않고 그대로 말한다.
- 무엇을 찾는지 알아듣지 못했다 → 알아듣지 못했다고 답한다. 뉴스를 살피지 않는다.
- 저장된 뉴스가 없다 → 없다고 답한다. LLM에 더 묻지 않는다.
- 저장된 뉴스 가운데 그 테마의 것이 없다 → 없다고 답한다.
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
from kmec.store.db import connect, latest_documents

TAG = "[대화]"
TYPING_MARK = "말> "
ANSWERED, NOT_ANSWERED = 0, 2
# 말 한 번에 살펴보는 뉴스 제목 수(최근 것부터). 제목마다 LLM에 한 번 묻기 때문에 정해 둔다.
NEWS_PER_REPLY = 20

# 답의 종류. 앞의 셋이 가드레일이다.
NOT_UNDERSTOOD = "not_understood"   # 무엇을 찾는지 알아듣지 못했다
NO_NEWS = "no_news"                 # 저장된 뉴스가 없다
NO_MATCH = "no_match"               # 저장된 뉴스 가운데 그 테마의 것이 없다
FOUND = "found"                     # 그 테마의 뉴스를 찾았다


@dataclass(frozen=True, slots=True)
class ChatReply:
    """말 한 번에 대한 답."""
    message: str                   # 사용자가 적은 말
    kind: str                      # 답의 종류 (위 네 가지 가운데 하나)
    theme: str | None              # 알아들은 찾는 테마. 알아듣지 못했으면 None
    looked: int                    # 살펴본 뉴스 제목 수
    found: tuple[Document, ...]    # 그 테마로 가른 뉴스 (최근 것부터)
    text: str                      # 답의 글. 정해 둔 문장으로 만든 것이다


# ── 답의 글 ───────────────────────────────────────────────────────────────────

def _heard(theme: str) -> str:
    return f'"{theme}" 이야기를 찾으시는군요.'


def not_understood_reply(message: str, themes: Sequence[str]) -> ChatReply:
    text = f"무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 {', '.join(themes)}입니다."
    return ChatReply(message, NOT_UNDERSTOOD, None, 0, (), text)


def no_news_reply(message: str, theme: str) -> ChatReply:
    text = f"{_heard(theme)} 저장된 뉴스가 없어서 알려 드릴 것이 없습니다."
    return ChatReply(message, NO_NEWS, theme, 0, (), text)


def searched_reply(message: str, theme: str, looked: int, found: Sequence[Document]) -> ChatReply:
    """저장된 뉴스를 살펴본 뒤의 답. 찾은 것이 없으면 없다고 적는다."""
    if not found:
        text = f'{_heard(theme)} 저장된 뉴스 가운데 최근 {looked}건을 살폈지만 "{theme}" 뉴스는 없었습니다.'
        return ChatReply(message, NO_MATCH, theme, looked, (), text)
    text = f"{_heard(theme)} 저장된 뉴스 가운데 최근 {looked}건에서 {len(found)}건을 찾았습니다."
    return ChatReply(message, FOUND, theme, looked, tuple(found), text)


# ── 답하기 ────────────────────────────────────────────────────────────────────

def recent_news(settings: Settings, limit: int = NEWS_PER_REPLY) -> list[Document]:
    """저장된 뉴스 가운데 최근 것. DB가 없으면 만들지 않고 "없음"으로 답한다."""
    if not settings.db_file.is_file():
        return []
    conn = connect(settings.db_file)
    try:
        return latest_documents(conn, NEWS_SOURCE, limit)
    finally:
        conn.close()


def understood_theme(listener: ThemeAsker, message: str) -> str | None:
    """말에서 알아들은 찾는 테마. "관계없음"을 골랐거나 답을 읽지 못했으면 None."""
    bucket = listener.answer(message).bucket
    return bucket if bucket in listener.choices.themes else None


def reply_with(listener: ThemeAsker, settings: Settings, message: str) -> ChatReply:
    """말 한 번에 답한다. 가드레일에 걸리면 거기서 끝내고 LLM에 더 묻지 않는다."""
    theme = understood_theme(listener, message)
    if theme is None:
        return not_understood_reply(message, listener.choices.themes)
    news = recent_news(settings)
    if not news:
        return no_news_reply(message, theme)
    found = [document for document in news if listener.answer(document.title).bucket == theme]
    return searched_reply(message, theme, len(news), found)


@dataclass(frozen=True, slots=True)
class ChatResult:
    """실행 화면에 돌려주는 것."""
    model: str
    reply: ChatReply | None      # LLM 쪽 문제로 답하지 못했으면 None
    stop_reason: str | None      # 답하지 못한 이유. 답했으면 None


def chat(settings: Settings, message: str, *, traps_number: int = DEFAULT_TRAPS) -> ChatResult:
    """말 한 번에 답한다. 실행 화면이 쓴다.

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    뉴스를 살피다 멈춰도 살핀 데까지의 답은 내지 않는다. 일부만 보고 "없었다"고 말하지 않기 위해서다.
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
