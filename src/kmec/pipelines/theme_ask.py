"""칸 묻기: 제목을 직접 넣어, LLM이 그 제목을 어느 테마 칸에 넣는지 본다 (docs/design.md 18번).

    python -m kmec.pipelines.theme_ask "누리산업, 옥상 발전 설비 수주"
    python -m kmec.pipelines.theme_ask

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 한다. 실제 자료(data/)는 읽지도 쓰지도 않고,
물은 것을 어디에도 적어 두지 않는다.

- 제목을 명령 뒤에 적으면 그 제목들을 묻는다. 적지 않으면 한 줄에 하나씩 받아 묻고, 빈 줄에서 끝난다.
- 칸은 테마 함정 파일에 적힌 묶음에서 읽는다 (--traps, 기본 1). 실제로 쓸 묶음은 아직 정하지 않았다.
- --target: 찾는 테마. 그 칸으로 간 제목만 "남음"으로 적는다. 기본은 테마 함정 파일의 찾는 테마.
- --compare: 견줄 방식인 LLM 예/아니오의 답도 함께 보여 준다.
- --model: 설정에 적힌 모델 대신 다른 모델에 묻는다.

끝나는 값: 0 = 물었음, 2 = Ollama 문제로 묻지 못했거나 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.theme_traps import InvalidThemeTraps, ThemeTrapSet, load_theme_traps
from kmec.label.llm import LlmClient, labeler_name
from kmec.label.theme_llm import (
    ChoiceQuestion,
    ThemeConfirmer,
    ask,
    bucket_question,
    confirmer_name,
    load_theme_prompt,
    make_confirmer,
    yes_no_question,
)
from kmec.pipelines.label_llm import make_llm_client, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_traps import STOPS, YES_NO_METHOD

TAG = "[칸 묻기]"
TYPING_MARK = "제목> "
DEFAULT_TRAPS = 1          # 칸을 읽어 오는 테마 함정의 번호
ASKED, NOT_ASKED = 0, 2


# ── 묻기 전에 알 수 있는 것 ───────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class ThemeChoices:
    """물을 때 고를 수 있는 것. LLM을 부르지 않고 읽는다."""
    traps_file: str               # 칸을 읽어 온 테마 함정 파일의 이름
    default_target: str           # 따로 고르지 않았을 때의 찾는 테마
    themes: tuple[str, ...]       # 찾는 테마로 고를 수 있는 이름
    buckets: tuple[str, ...]      # LLM이 고를 수 있는 칸 (테마들과 "관계없음")
    theme_group: str              # 묶음의 지문. 칸의 이름이나 설명이 바뀌면 달라진다


def _trap_set(settings: Settings, traps_number: int) -> ThemeTrapSet:
    traps_file = settings.theme_traps_file(traps_number)
    if not traps_file.is_file():
        raise InvalidSettings(f"그 번호의 테마 함정 파일이 없습니다: {traps_file}")
    return load_theme_traps(traps_file)


def read_theme_choices(settings: Settings, traps_number: int = DEFAULT_TRAPS) -> ThemeChoices:
    trap_set = _trap_set(settings, traps_number)
    group = trap_set.group
    return ThemeChoices(settings.theme_traps_file(traps_number).name, trap_set.target,
                        group.names, group.choices, group.fingerprint)


# ── 묻기 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class TitleAnswer:
    """제목 하나에 대한 답."""
    title: str
    bucket: str                    # LLM이 고른 칸. 답을 읽지 못했으면 그렇다는 글
    kept: bool                     # 찾는 테마의 칸을 골랐는가
    yes_no: str | None             # 견줄 방식(LLM 예/아니오)의 답. 묻지 않았으면 None
    kept_by_yes_no: bool | None

    @property
    def methods_differ(self) -> bool:
        """두 방식이 남길지 말지를 다르게 답했는가."""
        return self.kept_by_yes_no is not None and self.kept_by_yes_no != self.kept


@dataclass(frozen=True, slots=True)
class ThemeAsker:
    """제목을 받아 LLM에 묻는 것. 찾는 테마와 물음이 정해져 있다."""
    client: LlmClient
    target: str
    choices: ThemeChoices
    bucket_prompt_version: int
    bucket: ChoiceQuestion
    yes_no: ChoiceQuestion | None   # 견줄 방식도 물을 때만

    @property
    def theme_group(self) -> str:
        """묶음의 지문."""
        return self.choices.theme_group

    @property
    def labeler(self) -> str:
        """이 물음으로 테마 라벨을 붙일 때의 라벨러 이름. 모델이나 칸 고르기 프롬프트 판이 바뀌면 이름도 바뀐다."""
        return labeler_name(self.client.model, self.bucket_prompt_version)

    def answer(self, title: str) -> TitleAnswer:
        chosen = ask(self.client, self.bucket, title)
        kept = chosen == self.bucket.kept_choice
        if self.yes_no is None:
            return TitleAnswer(title, chosen, kept, None, None)
        said = ask(self.client, self.yes_no, title)
        return TitleAnswer(title, chosen, kept, said, said == self.yes_no.kept_choice)


def open_asker(settings: Settings, *, traps_number: int = DEFAULT_TRAPS, target: str | None = None,
               compare: bool = False) -> ThemeAsker:
    """설정대로 묻는 것을 만든다. Ollama에 모델이 있는지까지 확인한다. LLM 쪽 문제는 STOPS로 올린다."""
    trap_set = _trap_set(settings, traps_number)
    group, target = trap_set.group, target or trap_set.target
    if target not in group.names:
        raise InvalidSettings(f"그 이름의 칸이 없습니다: {target} (있는 칸: {', '.join(group.names)})")
    theme = settings.theme
    bucket_prompt = load_theme_prompt(settings.theme_bucket_prompt_file, theme.bucket_prompt_version)
    yes_no = None
    if compare:
        yes_no_prompt = load_theme_prompt(settings.theme_yes_no_prompt_file, theme.yes_no_prompt_version)
        yes_no = yes_no_question(yes_no_prompt, group, target)
    client = make_llm_client(settings.llm)
    require_model(client)
    return ThemeAsker(client, target, read_theme_choices(settings, traps_number),
                      bucket_prompt.version, bucket_question(bucket_prompt, group, target), yes_no)


# ── 테마 확인 ─────────────────────────────────────────────────────────────────

def open_confirmer(settings: Settings, *, traps_number: int = DEFAULT_TRAPS) -> ThemeConfirmer:
    """설정대로 테마 확인을 하는 것을 만든다. Ollama에 확인하는 모델이 있는지까지 확인한다. LLM 쪽 문제는 STOPS로 올린다."""
    group = _trap_set(settings, traps_number).group
    prompt = load_theme_prompt(settings.theme_yes_no_prompt_file, settings.theme.yes_no_prompt_version)
    client = make_llm_client(settings.confirm_llm)
    require_model(client)
    return make_confirmer(client, prompt, group)


def configured_labeler(settings: Settings) -> str:
    """설정대로 테마 라벨을 붙일 때의 라벨러 이름. Ollama에 묻지 않고 안다."""
    return labeler_name(settings.llm.model, settings.theme.bucket_prompt_version)


def configured_confirmer(settings: Settings) -> str:
    """설정대로 테마 확인을 할 때의 확인한 쪽 이름. Ollama에 묻지 않고 안다."""
    return confirmer_name(settings.theme.confirm_model, settings.theme.yes_no_prompt_version)


@dataclass(frozen=True, slots=True)
class AskResult:
    """제목 여러 개를 한 번에 물은 결과."""
    model: str
    target: str
    answers: tuple[TitleAnswer, ...]   # 멈췄으면 멈추기 전까지의 것
    stop_reason: str | None            # LLM 쪽 문제로 멈췄으면 그 이유. 끝까지 물었으면 None


def ask_titles(settings: Settings, titles: Sequence[str], *, target: str | None = None,
               compare: bool = False, traps_number: int = DEFAULT_TRAPS) -> AskResult:
    """제목들을 차례로 묻는다. 지운 옛 화면이 쓰던 것이고, 지금은 시험만 부른다 (명령은 run_theme_ask를 쓴다).

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    target = target or read_theme_choices(settings, traps_number).default_target
    answers: list[TitleAnswer] = []
    try:
        asker = open_asker(settings, traps_number=traps_number, target=target, compare=compare)
        for title in titles:
            answers.append(asker.answer(title))
    except STOPS as error:
        return AskResult(settings.llm.model, target, tuple(answers), str(error))
    return AskResult(settings.llm.model, target, tuple(answers), None)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def verdict(was_kept: bool) -> str:
    return "남음" if was_kept else "걸러짐"


def one_line(title: str) -> str:
    """제목을 한 줄로: 줄바꿈과 겹친 빈칸을 빈칸 하나로 바꾼다."""
    return " ".join(title.split())


def answer_line(answer: TitleAnswer) -> str:
    """답 하나를 실행 화면에 적을 한 줄로."""
    line = f"{answer.title} → {answer.bucket} ({verdict(answer.kept)})"
    if answer.yes_no is None:
        return line
    line += f" | {YES_NO_METHOD}: {answer.yes_no} ({verdict(answer.kept_by_yes_no)})"
    return line + " | 두 방식의 답이 다름" if answer.methods_differ else line


def typed_lines(read_line: Callable[[], str], mark: str = TYPING_MARK) -> Iterator[str]:
    """한 줄에 하나씩 받은 글. 줄마다 앞에 mark를 적는다. 빈 줄이 오거나 더 받을 것이 없으면 끝난다."""
    while True:
        print(mark, end="", flush=True)
        line = one_line(read_line())
        if not line:
            print()
            return
        yield line


def run_theme_ask(settings: Settings, titles: Iterable[str], *, traps_number: int,
                  target: str | None, compare: bool) -> int:
    """제목들을 차례로 묻고 답을 실행 화면에 적는다. LLM 쪽 문제는 STOPS로 올린다."""
    asker = open_asker(settings, traps_number=traps_number, target=target, compare=compare)
    print(f'{TAG} 모델 {asker.client.model}, 칸 고르기 프롬프트 {asker.bucket_prompt_version}판, '
          f'찾는 테마 "{asker.target}"')
    print(f"{TAG} 고를 수 있는 칸 ({asker.choices.traps_file}): {', '.join(asker.choices.buckets)}")
    for title in titles:
        print(f"{TAG} {answer_line(asker.answer(title))}")
    return ASKED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.theme_ask",
        description="제목을 직접 넣어, LLM이 어느 테마 칸에 넣는지 봅니다.")
    parser.add_argument("titles", nargs="*", metavar="제목",
                        help="물을 제목. 적지 않으면 한 줄에 하나씩 받습니다 (빈 줄에서 끝남)")
    parser.add_argument("--traps", type=int, default=DEFAULT_TRAPS, metavar="번호",
                        help=f"칸을 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml, 기본 {DEFAULT_TRAPS})")
    parser.add_argument("--target", default=None, metavar="테마",
                        help="찾는 테마. 기본은 테마 함정 파일의 찾는 테마")
    parser.add_argument("--compare", action="store_true", help="LLM 예/아니오의 답도 함께 보여 줍니다")
    parser.add_argument("--model", default=None, help="설정에 적힌 모델 대신 이 모델에 묻습니다")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    titles = [title for title in map(one_line, args.titles) if title] or typed_lines(sys.stdin.readline)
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
