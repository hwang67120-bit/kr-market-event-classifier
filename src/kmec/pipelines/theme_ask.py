"""칸 묻기: 제목을 직접 넣어, LLM이 그 제목을 어느 테마 칸에 넣는지 본다 (docs/design.md 18번).

    PYTHONPATH=src .venv/bin/python -m kmec.pipelines.theme_ask "누리산업, 옥상 발전 설비 수주"
    PYTHONPATH=src .venv/bin/python -m kmec.pipelines.theme_ask

저장소 폴더에서 실행한다. LLM 서버(Ollama)가 켜져 있어야 한다. 실제 자료(data/)는 읽지도 쓰지도 않고,
물은 것을 어디에도 적어 두지 않는다.

- 제목을 명령 뒤에 적으면 그 제목들을 묻는다. 적지 않으면 한 줄에 하나씩 받아 묻고, 빈 줄에서 끝난다.
- 칸은 테마 함정 파일에 적힌 묶음에서 읽는다 (--traps, 기본 1). 실제로 쓸 묶음은 아직 정하지 않았다.
- --target: 찾는 테마. 그 칸으로 간 제목만 "남음"으로 적는다. 기본은 테마 함정 파일의 찾는 테마.
- --compare: 견줄 방식인 LLM 예/아니오의 답도 함께 보여 준다.
- --model: 설정에 적힌 모델 대신 다른 모델에 묻는다.

끝나는 값: 0 = 물었음, 2 = LLM 서버 문제로 묻지 못했거나 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.theme_traps import InvalidThemeTraps, load_theme_traps
from kmec.label.llm import LlmClient
from kmec.label.theme_llm import ChoiceQuestion, ask, bucket_question, load_theme_prompt, yes_no_question
from kmec.pipelines.label_llm import make_llm_client, require_model
from kmec.pipelines.theme_traps import STOPS, YES_NO_METHOD

TAG = "[칸 묻기]"
TYPING_MARK = "제목> "
ASKED, NOT_ASKED = 0, 2


def verdict(was_kept: bool) -> str:
    return "남음" if was_kept else "걸러짐"


def one_line(title: str) -> str:
    """제목을 한 줄로: 줄바꿈과 겹친 빈칸을 빈칸 하나로 바꾼다."""
    return " ".join(title.split())


def answer_line(client: LlmClient, title: str, bucket: ChoiceQuestion,
                yes_no: ChoiceQuestion | None) -> str:
    """제목 하나를 묻고, 실행 화면에 적을 한 줄을 만든다."""
    chosen = ask(client, bucket, title)
    kept_by_bucket = chosen == bucket.kept_choice
    line = f"{title} → {chosen} ({verdict(kept_by_bucket)})"
    if yes_no is None:
        return line
    said = ask(client, yes_no, title)
    kept_by_yes_no = said == yes_no.kept_choice
    line += f" | {YES_NO_METHOD}: {said} ({verdict(kept_by_yes_no)})"
    return line if kept_by_bucket == kept_by_yes_no else line + " | 두 방식의 답이 다름"


def typed_titles(read_line: Callable[[], str]) -> Iterator[str]:
    """한 줄에 하나씩 받은 제목. 빈 줄이 오거나 더 받을 것이 없으면 끝난다."""
    while True:
        print(TYPING_MARK, end="", flush=True)
        title = one_line(read_line())
        if not title:
            print()
            return
        yield title


def run_theme_ask(settings: Settings, titles: Iterable[str], *, traps_number: int,
                  target: str | None, compare: bool) -> int:
    """제목들을 차례로 묻고 답을 실행 화면에 적는다. LLM 쪽 문제는 STOPS로 올린다."""
    traps_file = settings.theme_traps_file(traps_number)
    if not traps_file.is_file():
        raise InvalidSettings(f"그 번호의 테마 함정 파일이 없습니다: {traps_file}")
    trap_set = load_theme_traps(traps_file)
    group, target = trap_set.group, target or trap_set.target
    if target not in group.names:
        raise InvalidSettings(f"그 이름의 칸이 없습니다: {target} (있는 칸: {', '.join(group.names)})")
    theme = settings.theme
    bucket_prompt = load_theme_prompt(settings.theme_bucket_prompt_file, theme.bucket_prompt_version)
    bucket = bucket_question(bucket_prompt, group, target)
    yes_no = None
    if compare:
        yes_no_prompt = load_theme_prompt(settings.theme_yes_no_prompt_file, theme.yes_no_prompt_version)
        yes_no = yes_no_question(yes_no_prompt, group, target)
    client = make_llm_client(settings.llm)
    require_model(client)

    print(f'{TAG} 모델 {client.model}, 칸 고르기 프롬프트 {bucket_prompt.version}판, 찾는 테마 "{target}"')
    print(f"{TAG} 고를 수 있는 칸 ({traps_file.name}): {', '.join(group.choices)}")
    for title in titles:
        print(f"{TAG} {answer_line(client, title, bucket, yes_no)}")
    return ASKED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.theme_ask",
        description="제목을 직접 넣어, LLM이 어느 테마 칸에 넣는지 봅니다.")
    parser.add_argument("titles", nargs="*", metavar="제목",
                        help="물을 제목. 적지 않으면 한 줄에 하나씩 받습니다 (빈 줄에서 끝남)")
    parser.add_argument("--traps", type=int, default=1, metavar="번호",
                        help="칸을 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml, 기본 1)")
    parser.add_argument("--target", default=None, metavar="테마",
                        help="찾는 테마. 기본은 테마 함정 파일의 찾는 테마")
    parser.add_argument("--compare", action="store_true", help="LLM 예/아니오의 답도 함께 보여 줍니다")
    parser.add_argument("--model", default=None, help="설정에 적힌 모델 대신 이 모델에 묻습니다")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    titles = [title for title in map(one_line, args.titles) if title] or typed_titles(sys.stdin.readline)
    try:
        if args.model is not None:
            settings = replace(settings, llm=replace(settings.llm, model=args.model))
        return run_theme_ask(settings, titles, traps_number=args.traps, target=args.target,
                             compare=args.compare)
    except (InvalidSettings, InvalidThemeTraps) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_ASKED
    except STOPS as error:
        print(f"{TAG} 묻지 못함: {error}")
        return NOT_ASKED


if __name__ == "__main__":
    sys.exit(main())
