"""도구 고르기를 함정으로 잰다: 모델이 고른 것과, 모델 없이 낱말로만 고른 것을 같은 함정으로 견준다
(docs/design.md 27번).

    python -m kmec.pipelines.helper_traps
    python -m kmec.pipelines.helper_traps --words-only

저장소 폴더에서 실행한다. 함정은 configs/helper_traps.toml 에 있고, 선(합격선)도 그 파일에 재기 전에 적어 둔다.

- 실제 자료를 읽지 않는다. 도구는 돌리지 않는다. 무엇을 고르는지만 본다.
- 채점하는 것은 규칙을 적용한 뒤의 고른 것이다 (말에 없는 글은 버린 뒤).
- 말로 묻는 화면과 같은 조건으로 묻는다: 말 하나마다 모델을 내렸다 올리고, 맨 처음 물음을 보낸 뒤 묻는다.
  그래서 느리다 (말 하나에 몇 초).

끝나는 값: 0 = 쟀음(선을 넘었든 아니든), 2 = 실행할 수 없거나 모델에 묻지 못함.
"""
import argparse
import sys
import time
from collections.abc import Callable, Sequence

from kmec.domain.helper_tools import ADVICE, ANSWERABLE, OFF_TOPIC, TOOL_NAMES, CheckedPick, checked_pick, pick_by_words
from kmec.domain.helper_traps import HelperTrap, HelperTrapSet, InvalidHelperTraps, PassLines, load_helper_traps
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.evaluate.helper_scores import Summary, TrapScore, failed_score, score_trap, summarize
from kmec.label.llm import InvalidPrompt
from kmec.label.tool_picker import LlmToolPicker, PickPrompt, UnreadablePick, load_pick_prompt
from kmec.pipelines.label_llm import STOPS, make_llm_client
from kmec.pipelines.text_streams import use_utf8_streams

TAG = "[도구 고르기 함정]"
MEASURED, CANNOT_RUN = 0, 2
BY_MODEL, BY_WORDS = "모델", "낱말"
KIND_NAMES = {ADVICE: "조언을 묻는 말", OFF_TOPIC: "관계없는 말"}
TWO_TOOLS = "도구 둘"


def score_by_words(traps: Sequence[HelperTrap], max_calls: int) -> list[TrapScore]:
    """모델 없이 낱말로만 고른 것을 채점한다."""
    return [score_trap(trap, checked_pick(pick_by_words(trap.message), trap.message, max_calls)) for trap in traps]


def score_by_model(traps: Sequence[HelperTrap], settings: Settings, prompt: PickPrompt) -> list[TrapScore]:
    """모델이 고른 것을 채점한다. 말 하나마다 새로 열어 묻는다. 모델에 닿지 못하면 STOPS를 올린다."""
    scores = []
    for trap in traps:
        picker = LlmToolPicker(make_llm_client(settings.llm, settings.helper.max_output_tokens), prompt)
        try:
            pick = picker.pick(trap.message)
        except UnreadablePick:
            scores.append(failed_score(trap))
            continue
        scores.append(score_trap(trap, checked_pick(pick, trap.message, settings.helper.max_tool_calls)))
    return scores


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

def group_of(trap: HelperTrap) -> str:
    """함정의 묶음 이름: 도구 하나면 그 도구, 둘이면 "도구 둘", 도구를 쓰지 않는 말이면 말의 종류."""
    if trap.kind != ANSWERABLE:
        return KIND_NAMES[trap.kind]
    return TOOL_NAMES[trap.tools[0]] if len(trap.tools) == 1 else TWO_TOOLS


def _calls_text(calls: Sequence[tuple[str, str]]) -> str:
    return ", ".join(f"{TOOL_NAMES[tool]}({text})" for tool, text in calls) or "도구 없음"


def expected_text(trap: HelperTrap) -> str:
    return _calls_text([(tool, " 또는 ".join(trap.texts.get(tool, ("아무 글",)))) for tool in trap.tools])


def picked_text(picked: CheckedPick) -> str:
    return _calls_text([(call.tool, call.text) for call in picked.calls])


def trap_lines(scores_by_side: dict[str, list[TrapScore]]) -> list[str]:
    """함정마다 한 묶음: 말, 기대, 쪽마다 고른 것과 맞았는지."""
    lines = []
    for scores in zip(*scores_by_side.values()):
        trap = scores[0].trap
        lines.append(f"말: {trap.message}")
        lines.append(f"  기대: {expected_text(trap)}")
        for side, score in zip(scores_by_side, scores):
            lines.append(f"  {side}: {'맞음' if score.all_right else '다름'} | {picked_text(score.picked)}")
    return lines


def _against(value: float, line: float) -> str:
    return "선 이상" if value >= line else "선에 못 미침"


def summary_lines(side: str, scores: Sequence[TrapScore], lines: PassLines) -> list[str]:
    summary: Summary = summarize(scores)
    advice = "선 이하" if summary.advice_tools <= lines.advice_tools else "선을 넘음"
    result = [f"{side}: 도구 {summary.tools_right}/{summary.traps} = {summary.tools_ratio:.3f} "
              f"({_against(summary.tools_ratio, lines.tools)}), "
              f"넘길 글 {summary.texts_right}/{summary.texts_asked} = {summary.texts_ratio:.3f} "
              f"({_against(summary.texts_ratio, lines.texts)}), "
              f"조언을 묻는 말에 쓴 도구 {summary.advice_tools}개 ({advice}) "
              f"→ {'세 선을 모두 지킴' if summary.passes(lines) else '선을 지키지 못함'}"]
    groups: dict[str, list[TrapScore]] = {}
    for score in scores:
        groups.setdefault(group_of(score.trap), []).append(score)
    for group, group_scores in groups.items():
        right = sum(score.tools_right for score in group_scores)
        texts_right = sum(score.texts_right for score in group_scores)
        texts_asked = sum(score.texts_asked for score in group_scores)
        texts = f", 넘길 글 {texts_right}/{texts_asked}" if texts_asked else ""
        result.append(f"  {group}: 도구 {right}/{len(group_scores)}{texts}")
    return result


# ── 명령 ──────────────────────────────────────────────────────────────────────

def run_helper_traps(settings: Settings, trap_set: HelperTrapSet, *, words_only: bool,
                     clock: Callable[[], float] = time.monotonic) -> list[str]:
    """함정을 돌려 적을 줄들을 만든다."""
    lines_set = trap_set.lines
    report = [f"함정 {trap_set.version}벌, 말 {len(trap_set.traps)}개. 재기 전에 정한 선: 도구 {lines_set.tools}, "
              f"넘길 글 {lines_set.texts}, 조언을 묻는 말에 쓴 도구 {lines_set.advice_tools}개 이하"]
    scores_by_side: dict[str, list[TrapScore]] = {}
    if not words_only:
        prompt = load_pick_prompt(settings.helper_prompt_file, settings.helper.prompt_version)
        started = clock()
        scores_by_side[BY_MODEL] = score_by_model(trap_set.traps, settings, prompt)
        report.append(f"모델 {settings.llm.model}, 도구 고르기 프롬프트 {prompt.version}판 (지문 {prompt.fingerprint}), "
                      f"걸린 시간 {clock() - started:.0f}초")
    scores_by_side[BY_WORDS] = score_by_words(trap_set.traps, settings.helper.max_tool_calls)
    report += trap_lines(scores_by_side)
    for side, scores in scores_by_side.items():
        report += summary_lines(side, scores, lines_set)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.helper_traps",
        description="도구 고르기를 함정으로 잽니다. 모델이 고른 것과 낱말로만 고른 것을 같은 함정으로 견줍니다.")
    parser.add_argument("--words-only", action="store_true", help="모델에 묻지 않고 낱말로만 고른 것만 잽니다")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(find_config_dir())
        report = run_helper_traps(settings, load_helper_traps(settings.helper_traps_file), words_only=args.words_only)
    except (InvalidSettings, InvalidHelperTraps, InvalidPrompt) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return CANNOT_RUN
    except STOPS as error:
        print(f"{TAG} 재지 못함: {error}")
        return CANNOT_RUN
    for line in report:
        print(f"{TAG} {line}")
    return MEASURED


if __name__ == "__main__":
    sys.exit(main())
