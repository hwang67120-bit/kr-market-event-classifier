"""테마 함정 검사: 답을 아는 지어낸 제목으로, 테마 가르기가 옆 테마를 걸러 내는지 잰다 (docs/design.md 18번).

    python -m kmec.pipelines.theme_traps --traps 2
    python -m kmec.pipelines.theme_traps --traps 2 --compare --save
    python -m kmec.pipelines.theme_traps --traps 2 --confirm --save

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 한다. 실제 자료(data/)는 읽지도 쓰지도 않는다.

- 기본: 설계가 고른 방식(LLM 칸 고르기)만 잰다.
- --compare: 견줄 방식 넷(벡터 유사성만, 형제 테마끼리 견주기, 낱말 규칙, LLM 예/아니오)도 잰다.
  임베딩 모델(글을 벡터로 바꾸는 모델)이 Ollama에 있어야 한다.
- --confirm: 칸 고르기가 남긴 제목에 테마 확인을 붙인 방식(칸 고르기 뒤 테마 확인)도 잰다 (docs/design.md 22번).
  확인하는 모델(configs/base.toml 의 theme.confirm_model)이 Ollama에 있어야 한다.
- --model: 설정에 적힌 모델 대신 다른 모델로 잰다.
- --save: 제목별 결과를 results/ 에 적는다.

끝나는 값: 0 = LLM 칸 고르기가 모두 맞음, 1 = 틀린 것이 있음, 2 = Ollama 문제로 재지 못함.
"""
import argparse
import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.themes import CONFIRMED, VERDICT_NAMES
from kmec.domain.theme_traps import (
    DROP,
    KEEP,
    UNDECIDED,
    InvalidThemeTraps,
    ThemeTrap,
    ThemeTrapSet,
    load_theme_traps,
)
from kmec.label.llm import LlmClient
from kmec.label.ollama_client import (
    FIXED_SEED,
    THINKS_BEFORE_ANSWERING,
    LlmRequestRejected,
    LlmUnavailable,
    OllamaEmbedder,
)
from kmec.label.theme_baselines import (
    Embedder,
    best_threshold,
    bucket_text,
    has_theme_word,
    lead_over_siblings,
    similarity,
)
from kmec.label.theme_llm import (
    ChoiceQuestion,
    ThemeConfirmer,
    ThemePrompt,
    ask,
    bucket_question,
    load_theme_prompt,
    make_confirmer,
    yes_no_question,
)
from kmec.pipelines.label_llm import ModelNotOnServer, make_llm_client, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.runs import current_commit

# 방식의 이름. 실행 화면과 결과 파일에 이 이름으로 적힌다
BUCKET_METHOD = "LLM 칸 고르기"
YES_NO_METHOD = "LLM 예/아니오"
SIMILARITY_METHOD = "벡터 유사성만"
SIBLING_METHOD = "형제 테마끼리 견주기"
WORD_METHOD = "낱말 규칙"
CONFIRMED_METHOD = "칸 고르기 뒤 테마 확인"

FAR_WORD = "반도체"              # 테마 이름끼리의 유사성을 볼 때 함께 재는, 테마와 관계없는 낱말
RESULT_FOLDER = "theme-traps"    # results/<날짜>-theme-traps/ 에 적는다
TAG = "[테마 함정]"

# LLM 쪽 문제로 재지 못한 것으로 보는 오류들
STOPS = (LlmUnavailable, LlmRequestRejected, ModelNotOnServer)
ALL_RIGHT, SOME_WRONG, NOT_MEASURED = 0, 1, 2

_NOT_FOR_FILE_NAME = re.compile(r"[^a-z0-9.\-]+")


# ── 가른 결과 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class TrapOutcome:
    trap: ThemeTrap
    was_kept: bool   # 찾는 테마의 기사로 보고 남겼는가
    detail: str      # 그렇게 가른 까닭: 고른 칸, 답, 점수

    @property
    def passed(self) -> bool:
        """답과 맞았는가. 답을 정하지 않은 함정에는 뜻이 없다."""
        return self.was_kept == self.trap.should_be_kept


@dataclass(frozen=True, slots=True)
class MethodResult:
    """방식 하나로 함정 한 벌을 가른 결과."""
    method: str
    outcomes: tuple[TrapOutcome, ...]
    note: str = ""   # 숫자를 읽을 때 알아 둘 것 (예: 기준값)

    def with_expect(self, expect: str) -> list[TrapOutcome]:
        return [outcome for outcome in self.outcomes if outcome.trap.expect == expect]

    @property
    def decided(self) -> list[TrapOutcome]:
        """답을 정해 둔 함정의 결과. 점수는 이것으로만 낸다."""
        return [outcome for outcome in self.outcomes if outcome.trap.is_decided]

    @property
    def right(self) -> int:
        return sum(outcome.passed for outcome in self.decided)

    @property
    def total(self) -> int:
        return len(self.decided)


@dataclass(frozen=True, slots=True)
class BucketCheck:
    """설계가 고른 방식(LLM 칸 고르기)으로 잰 것."""
    result: MethodResult
    same_on_repeat: int        # 같은 함정을 한 번 더 물었을 때 같은 칸을 고른 수
    seconds_per_title: float


@dataclass(frozen=True, slots=True)
class Comparison:
    """견줄 방식 넷으로 잰 것."""
    results: tuple[MethodResult, ...]
    name_similarities: dict[str, float]   # 찾는 테마의 이름과 다른 이름의 유사성


# ── 방식마다 가르기 ───────────────────────────────────────────────────────────

def choice_result(method: str, client: LlmClient, question: ChoiceQuestion,
                  traps: Sequence[ThemeTrap]) -> MethodResult:
    """LLM에 함정을 하나씩 물어 가른다."""
    outcomes = []
    for trap in traps:
        choice = ask(client, question, trap.title)
        outcomes.append(TrapOutcome(trap, choice == question.kept_choice, choice))
    return MethodResult(method, tuple(outcomes))


def check_buckets(client: LlmClient, question: ChoiceQuestion, traps: Sequence[ThemeTrap],
                  timer: Callable[[], float] = time.monotonic) -> BucketCheck:
    """칸 고르기로 두 번 가른다. 점수는 첫 번째 것으로 내고, 두 번째는 같은 답이 나오는지만 본다."""
    ask(client, question, traps[0].title)   # 모델을 메모리에 올리는 시간이 재는 데 들어가지 않게 한 번 먼저 묻는다
    started = timer()
    first = choice_result(BUCKET_METHOD, client, question, traps)
    seconds_per_title = (timer() - started) / len(traps)
    second = choice_result(BUCKET_METHOD, client, question, traps)
    same = sum(a.detail == b.detail for a, b in zip(first.outcomes, second.outcomes, strict=True))
    return BucketCheck(first, same, round(seconds_per_title, 2))


def confirmed_result(bucket_result: MethodResult, confirmer: ThemeConfirmer, target: str) -> MethodResult:
    """칸 고르기가 남긴 제목만 확인하는 모델에 묻는다. 두 모델이 모두 찾는 테마라고 한 제목만 남는다."""
    outcomes = []
    for outcome in bucket_result.outcomes:
        if outcome.was_kept:
            verdict = confirmer.verdict(outcome.trap.title, target)
            outcome = TrapOutcome(outcome.trap, verdict == CONFIRMED, f"{outcome.detail} → {VERDICT_NAMES[verdict]}")
        outcomes.append(outcome)
    return MethodResult(CONFIRMED_METHOD, tuple(outcomes), note=f"확인하는 모델 {confirmer.client.model}")


def word_rule_result(trap_set: ThemeTrapSet) -> MethodResult:
    outcomes = []
    for trap in trap_set.traps:
        found = has_theme_word(trap.title, trap_set.target_words)
        outcomes.append(TrapOutcome(trap, found, "테마 낱말 있음" if found else "테마 낱말 없음"))
    return MethodResult(WORD_METHOD, tuple(outcomes), note=f"테마 낱말 {', '.join(trap_set.target_words)}")


def _score_result(method: str, traps: Sequence[ThemeTrap], scores: Sequence[float],
                  threshold: float, note: str) -> MethodResult:
    """점수가 기준값보다 높은 제목을 남긴다."""
    outcomes = tuple(TrapOutcome(trap, score > threshold, f"{score:+.4f}")
                     for trap, score in zip(traps, scores, strict=True))
    return MethodResult(method, outcomes, note)


def vector_results(embedder: Embedder, trap_set: ThemeTrapSet) -> list[MethodResult]:
    """벡터 유사성으로 가르는 두 방식: 벡터 유사성만, 형제 테마끼리 견주기."""
    traps = trap_set.traps
    titles = embedder.vectors([trap.title for trap in traps])
    target = embedder.vectors([bucket_text(trap_set.target_bucket)])[0]
    siblings = embedder.vectors([bucket_text(bucket) for bucket in trap_set.sibling_buckets])
    to_target = [similarity(title, target) for title in titles]
    leads = [lead_over_siblings(title, target, siblings) for title in titles]
    threshold = best_threshold(
        [score for trap, score in zip(traps, to_target) if trap.expect == KEEP],
        [score for trap, score in zip(traps, to_target) if trap.expect == DROP],
    )
    return [
        _score_result(SIMILARITY_METHOD, traps, to_target, threshold,
                      f"기준값 {threshold:.4f}. 답을 보고 가장 잘 맞게 고른 값이라 가장 좋게 나온 수"),
        _score_result(SIBLING_METHOD, traps, leads, 0.0, "기준값 0"),
    ]


def name_similarities(embedder: Embedder, trap_set: ThemeTrapSet) -> dict[str, float]:
    """찾는 테마의 이름과, 형제 테마의 이름들·관계없는 낱말의 유사성."""
    others = [*(bucket.name for bucket in trap_set.sibling_buckets), FAR_WORD]
    target, *vectors = embedder.vectors([trap_set.target, *others])
    return {name: round(similarity(target, vector), 3) for name, vector in zip(others, vectors, strict=True)}


def compare_methods(client: LlmClient, embedder: Embedder, trap_set: ThemeTrapSet,
                    yes_no_prompt: ThemePrompt) -> Comparison:
    question = yes_no_question(yes_no_prompt, trap_set.group, trap_set.target)
    results = (*vector_results(embedder, trap_set), word_rule_result(trap_set),
               choice_result(YES_NO_METHOD, client, question, trap_set.traps))
    return Comparison(results, name_similarities(embedder, trap_set))


# ── 실행 화면에 적기 ──────────────────────────────────────────────────────────

def _print_start(traps_file: Path, trap_set: ThemeTrapSet, model: str, bucket_prompt: ThemePrompt) -> None:
    print(f'{TAG} {traps_file.name}: 찾는 테마 "{trap_set.target}", 함정 {len(trap_set.traps)}개 '
          f"(진짜 {trap_set.count(KEEP)}, 가짜 {trap_set.count(DROP)}, "
          f"답을 정하지 않음 {trap_set.count(UNDECIDED)})")
    print(f"{TAG} 모델 {model}, 칸 고르기 프롬프트 {bucket_prompt.version}판")


def _kind_lines(outcomes: Sequence[TrapOutcome]) -> list[str]:
    """함정 종류별 맞은 수. 파일에 처음 나온 순서."""
    lines = []
    for kind in dict.fromkeys(outcome.trap.kind for outcome in outcomes):
        of_kind = [outcome for outcome in outcomes if outcome.trap.kind == kind]
        lines.append(f"{TAG}     {kind}: {sum(o.passed for o in of_kind)}/{len(of_kind)}")
    return lines


def _print_bucket_check(check: BucketCheck) -> None:
    result = check.result
    print(f"{TAG} {result.method}: {result.total}개 중 {result.right}개 맞음")
    for expect, name, verb in ((KEEP, "진짜 (남아야 함)", "남음"), (DROP, "가짜 (걸러져야 함)", "걸러 냄")):
        side = result.with_expect(expect)
        print(f"{TAG}   {name}: {len(side)}개 중 {sum(o.passed for o in side)}개 {verb}")
        for line in _kind_lines(side):
            print(line)
    _print_wrong_and_undecided(result)
    print(f"{TAG}   두 번 물어 같은 칸을 고른 제목 {check.same_on_repeat}/{len(result.outcomes)}, "
          f"제목 하나에 {check.seconds_per_title:.2f}초")


def _print_wrong_and_undecided(result: MethodResult) -> None:
    """틀린 함정과 답을 정하지 않은 함정을 하나씩 적는다."""
    for outcome in result.decided:
        if not outcome.passed:
            what = "진짜인데 걸러짐" if outcome.trap.should_be_kept else "가짜인데 남음"
            print(f"{TAG}   틀림 — {what} (답: {outcome.detail}): [{outcome.trap.kind}] {outcome.trap.title}")
    for outcome in result.with_expect(UNDECIDED):
        fate = "남음" if outcome.was_kept else "걸러짐"
        print(f"{TAG}   답을 정하지 않음 — {fate} (답: {outcome.detail}): "
              f"[{outcome.trap.kind}] {outcome.trap.title}")


def _both_sides(result: MethodResult) -> str:
    """진짜를 몇 개 남기고 가짜를 몇 개 걸러 냈는지 적은 글."""
    kept = sum(o.passed for o in result.with_expect(KEEP))
    dropped = sum(o.passed for o in result.with_expect(DROP))
    return (f"진짜 {kept}/{len(result.with_expect(KEEP))} 남음, "
            f"가짜 {dropped}/{len(result.with_expect(DROP))} 걸러 냄")


def _print_confirmed(result: MethodResult) -> None:
    print(f"{TAG} {result.method} ({result.note}): {result.total}개 중 {result.right}개 맞음 ({_both_sides(result)})")
    _print_wrong_and_undecided(result)


def _print_comparison(bucket_result: MethodResult, comparison: Comparison, target: str) -> None:
    print(f"{TAG} 방식별 맞은 수 ({bucket_result.total}개 중)")
    for result in (*comparison.results, bucket_result):
        note = f" — {result.note}" if result.note else ""
        print(f"{TAG}   {result.method}: {result.right} ({_both_sides(result)}){note}")
    print(f'{TAG} 테마 이름끼리의 벡터 유사성 ("{target}"과 견줌)')
    for name, value in comparison.name_similarities.items():
        print(f"{TAG}   {name}: {value:.3f}")


# ── 결과 파일 ─────────────────────────────────────────────────────────────────

def _method_record(result: MethodResult) -> dict:
    return {
        "method": result.method, "note": result.note, "right": result.right, "total": result.total,
        "outcomes": [{"title": o.trap.title, "kind": o.trap.kind, "expect": o.trap.expect,
                      "kept": o.was_kept, "detail": o.detail} for o in result.outcomes],
    }


def result_record(conditions: dict, check: BucketCheck, comparison: Comparison | None,
                  confirmed: MethodResult | None = None) -> dict:
    """결과 파일에 적는 내용: 잰 조건, 방식별 맞은 수, 제목별 결과."""
    compared = comparison.results if comparison else ()
    with_confirming = (confirmed,) if confirmed else ()
    return {
        "conditions": conditions,
        "same_on_repeat": check.same_on_repeat,
        "seconds_per_title": check.seconds_per_title,
        "name_similarities": comparison.name_similarities if comparison else None,
        "methods": [_method_record(result) for result in (check.result, *compared, *with_confirming)],
    }


def model_for_file_name(model: str) -> str:
    """모델 이름을 파일 이름에 쓸 수 있는 글자로 바꾼다. 예: qwen2.5:latest → qwen2.5-latest"""
    return _NOT_FOR_FILE_NAME.sub("-", model.lower())


def result_file(results_dir: Path, day: str, traps_number: int, model: str, compared: bool,
                confirmed: bool = False) -> Path:
    name = (f"traps{traps_number}-{model_for_file_name(model)}"
            f"{'-compare' if compared else ''}{'-confirm' if confirmed else ''}.json")
    return results_dir / f"{day}-{RESULT_FOLDER}" / name


def save_record(record: dict, path: Path) -> None:
    """결과를 적는다. 같은 날 같은 조건으로 다시 재면 그 파일을 새 결과로 바꾼다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def _make_embedder(settings: Settings) -> OllamaEmbedder:
    llm = settings.llm
    return OllamaEmbedder(llm.base_url, settings.theme.embedding_model,
                          timeout_seconds=llm.timeout_seconds, keep_alive_seconds=llm.keep_alive_seconds)


def _conditions(settings: Settings, traps_file: Path, trap_set: ThemeTrapSet, model_digest: str,
                bucket_prompt: ThemePrompt, yes_no_prompt: ThemePrompt | None, now: datetime, *,
                compared: bool, confirm_model_digest: str | None) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다. confirm_model_digest는 테마 확인도 쟀을 때만 있다."""
    llm = settings.llm
    conditions = {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "traps_file": traps_file.name, "target": trap_set.target,
        "traps": {expect: trap_set.count(expect) for expect in (KEEP, DROP, UNDECIDED)},
        "model": llm.model, "model_digest": model_digest, "num_ctx": llm.num_ctx,
        "max_output_tokens": llm.max_output_tokens, "seed": FIXED_SEED,
        "think": THINKS_BEFORE_ANSWERING,
        "bucket_prompt": {"version": bucket_prompt.version, "fingerprint": bucket_prompt.fingerprint},
    }
    if yes_no_prompt is not None:
        conditions["yes_no_prompt"] = {"version": yes_no_prompt.version,
                                       "fingerprint": yes_no_prompt.fingerprint}
    if compared:
        conditions["embedding_model"] = settings.theme.embedding_model
    if confirm_model_digest is not None:
        conditions["confirm_model"] = settings.theme.confirm_model
        conditions["confirm_model_digest"] = confirm_model_digest
    return conditions


def run_theme_traps(settings: Settings, traps_number: int, *, compare: bool, save: bool, confirm: bool = False,
                    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """테마 함정 한 벌을 재고, 실행 화면에 적고, 끝나는 값을 돌려준다. LLM 쪽 문제는 STOPS로 올린다."""
    traps_file = settings.theme_traps_file(traps_number)
    trap_set = load_theme_traps(traps_file)
    theme = settings.theme
    bucket_prompt = load_theme_prompt(settings.theme_bucket_prompt_file, theme.bucket_prompt_version)
    yes_no_prompt = (load_theme_prompt(settings.theme_yes_no_prompt_file, theme.yes_no_prompt_version)
                     if compare or confirm else None)
    client = make_llm_client(settings.llm)
    model_digest = require_model(client)
    # 확인하는 모델이 Ollama에 없으면 재기 전에 멈추도록, 물을 것을 먼저 만들어 둔다.
    confirmer = (make_confirmer(make_llm_client(settings.confirm_llm), yes_no_prompt, trap_set.group)
                 if confirm else None)
    confirm_model_digest = require_model(confirmer.client) if confirmer else None
    _print_start(traps_file, trap_set, client.model, bucket_prompt)

    question = bucket_question(bucket_prompt, trap_set.group, trap_set.target)
    check = check_buckets(client, question, trap_set.traps)
    _print_bucket_check(check)
    comparison = None
    if compare:
        comparison = compare_methods(client, _make_embedder(settings), trap_set, yes_no_prompt)
        _print_comparison(check.result, comparison, trap_set.target)
    confirmed = None
    if confirmer:   # 모델을 한 번만 바꾸도록, 칸을 고르는 모델로 잴 것을 다 잰 뒤에 묻는다
        confirmed = confirmed_result(check.result, confirmer, trap_set.target)
        _print_confirmed(confirmed)
    if save:
        moment = now()
        path = result_file(settings.results_dir, kst_day(moment).isoformat(), traps_number,
                           client.model, compare, confirm)
        conditions = _conditions(settings, traps_file, trap_set, model_digest, bucket_prompt, yes_no_prompt,
                                 moment, compared=compare, confirm_model_digest=confirm_model_digest)
        save_record(result_record(conditions, check, comparison, confirmed), path)
        print(f"{TAG} 제목별 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return ALL_RIGHT if check.result.right == check.result.total else SOME_WRONG


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.theme_traps",
        description="답을 아는 지어낸 제목(테마 함정)으로 테마 가르기를 잽니다.")
    parser.add_argument("--traps", type=int, required=True, metavar="번호",
                        help="잴 테마 함정의 번호 (configs/theme_traps_<번호>.toml)")
    parser.add_argument("--compare", action="store_true", help="견줄 방식 넷도 함께 잽니다")
    parser.add_argument("--confirm", action="store_true",
                        help="칸 고르기가 남긴 제목에 테마 확인을 붙인 방식도 함께 잽니다")
    parser.add_argument("--model", default=None, help="설정에 적힌 모델 대신 이 모델로 잽니다")
    parser.add_argument("--save", action="store_true", help="제목별 결과를 results/ 에 적습니다")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    try:
        if args.model is not None:
            settings = replace(settings, llm=replace(settings.llm, model=args.model))
        if not settings.theme_traps_file(args.traps).is_file():
            raise InvalidSettings(f"그 번호의 테마 함정 파일이 없습니다: {settings.theme_traps_file(args.traps)}")
        return run_theme_traps(settings, args.traps, compare=args.compare, confirm=args.confirm,
                               save=args.save)
    except (InvalidSettings, InvalidThemeTraps) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_MEASURED
    except STOPS as error:
        print(f"{TAG} 재지 못함: {error}")
        return NOT_MEASURED


if __name__ == "__main__":
    sys.exit(main())
