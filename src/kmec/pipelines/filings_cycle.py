"""공시 한 바퀴: 수집 → 정제 → 규칙 라벨을 차례로 돌린다.

    python -m kmec.pipelines.filings_cycle --demo
    python -m kmec.pipelines.filings_cycle --from 2026-01-02 --to 2026-01-02

--demo는 견본 공시(configs/demo_filings.toml)로 돈다. 인증키와 인터넷이 필요 없고,
자료는 data/demo/ 에 따로 쌓인다. --from/--to는 DART에서 받는다(인증키 필요).

한 단계가 멈추면 뒤 단계는 건너뛴다. 어느 단계에서 왜 멈췄는지를 돌려준다.
"""
import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import partial

from kmec.collect.dart import FilingListSource
from kmec.collect.demo import DemoDartClient, load_demo_filings
from kmec.domain.categories import load_categories
from kmec.domain.settings import Settings, find_config_dir, load_settings
from kmec.label.rules import load_rules
from kmec.pipelines.collect import collect_dart, make_dart_client
from kmec.pipelines.label_rules import FILING_SOURCE, label_filings_by_rules
from kmec.pipelines.label_rules import RUN_KIND as LABEL_RULES_RUN_KIND
from kmec.pipelines.normalize import normalize_source
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import connect
from kmec.store.runs import current_commit, fail_run, start_run

# 자료 종류
DEMO, REAL = "demo", "real"
DATASETS = (DEMO, REAL)
DATASET_NAMES = {DEMO: "견본", REAL: "실제"}

# 단계. 이 순서로만 돈다.
COLLECT, NORMALIZE, LABEL_RULES = "collect", "normalize", "label_rules"
STEPS = (COLLECT, NORMALIZE, LABEL_RULES)
STEP_NAMES = {COLLECT: "수집", NORMALIZE: "정제", LABEL_RULES: "규칙 라벨"}
# 단계마다 실행 기록에 남는 종류 이름
STEP_RUN_KINDS = {COLLECT: "collect_dart", NORMALIZE: f"normalize_{FILING_SOURCE}",
                  LABEL_RULES: LABEL_RULES_RUN_KIND}

# 단계의 결과
DONE, FAILED, SKIPPED = "done", "failed", "skipped"

_MAX_ERROR_LENGTH = 500


@dataclass(frozen=True, slots=True)
class FilingsJob:
    """한 바퀴에 필요한 것. 견본이든 실제든 모양이 같다."""
    dataset: str
    settings: Settings                           # 자료 폴더가 이미 자료 종류에 맞춰져 있다
    first: date | None                           # 수집할 기간. 수집 단계에서만 쓴다
    last: date | None
    make_client: Callable[[], FilingListSource]  # 수집 단계에서만 부른다 (실제 자료는 여기서 인증키를 읽는다)


@dataclass(frozen=True, slots=True)
class StepOutcome:
    step: str
    status: str                 # DONE, FAILED, SKIPPED
    counts: dict = field(default_factory=dict)
    error: str | None = None    # 멈췄을 때만: 오류의 종류와 설명


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def settings_for(settings: Settings, dataset: str) -> Settings:
    """그 자료 종류의 자료 폴더를 가리키는 설정. 견본은 실제 자료와 다른 폴더를 쓴다."""
    if dataset == DEMO:
        return settings.for_demo()
    if dataset == REAL:
        return settings
    raise ValueError(f"자료 종류는 {list(DATASETS)} 중 하나여야 합니다: {dataset!r}")


def plan_job(settings: Settings, dataset: str,
             first: date | None = None, last: date | None = None) -> FilingsJob:
    """자료 종류에 맞는 한 바퀴를 준비한다. 아직 아무것도 실행하지 않는다."""
    data_settings = settings_for(settings, dataset)
    if dataset == REAL:
        return FilingsJob(REAL, data_settings, first, last,
                          make_client=partial(make_dart_client, settings))
    if first is not None or last is not None:
        raise ValueError("견본 자료는 기간을 고르지 않습니다. 견본 파일에 든 날짜를 모두 받습니다.")
    filings = load_demo_filings(settings.demo_filings_file)
    return FilingsJob(DEMO, data_settings, filings.first_day, filings.last_day,
                      make_client=partial(DemoDartClient, filings))


# ── 단계 하나씩 ───────────────────────────────────────────────────────────────

def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:_MAX_ERROR_LENGTH]


def _prepare_collect(job: FilingsJob, conn: sqlite3.Connection,
                     now: Callable[[], datetime]) -> FilingListSource:
    """수집할 기간이 있는지 보고 수집기를 만든다.

    여기서 멈추면(예: 인증키 없음) 수집의 실행 기록이 시작되기 전이라 흔적이 남지 않는다.
    나중에 화면이 "수집에서 멈췄다"를 다시 보여 줄 수 있게, 멈춘 사실을 실행 기록에 직접 남긴다.
    """
    try:
        if job.first is None or job.last is None:
            raise ValueError("수집할 기간(시작일과 종료일)이 없습니다")
        return job.make_client()
    except Exception as error:
        run_id = start_run(conn, STEP_RUN_KINDS[COLLECT], now(),
                           current_commit(job.settings.repo_dir), {"stopped_before_start": True})
        fail_run(conn, run_id, now(), _describe(error))
        raise


def _collect(job: FilingsJob, conn: sqlite3.Connection, now: Callable[[], datetime]) -> dict:
    client = _prepare_collect(job, conn, now)
    return collect_dart(job.settings, conn, client, job.first, job.last, now=now)


def _normalize(job: FilingsJob, conn: sqlite3.Connection, now: Callable[[], datetime]) -> dict:
    return normalize_source(job.settings, conn, FILING_SOURCE, now=now)


def _label_by_rules(job: FilingsJob, conn: sqlite3.Connection, now: Callable[[], datetime]) -> dict:
    categories = load_categories(job.settings.categories_file)
    rules = load_rules(job.settings.rules_file, categories)
    return label_filings_by_rules(job.settings, conn, categories, rules, now=now)


_STEP_RUNNERS = {COLLECT: _collect, NORMALIZE: _normalize, LABEL_RULES: _label_by_rules}


def _run_one_step(job: FilingsJob, conn: sqlite3.Connection, step: str,
                  now: Callable[[], datetime]) -> StepOutcome:
    try:
        counts = _STEP_RUNNERS[step](job, conn, now)
    except Exception as error:   # 어느 단계에서 왜 멈췄는지 돌려주려고 오류의 종류를 가리지 않고 잡는다
        return StepOutcome(step, FAILED, error=_describe(error))
    return StepOutcome(step, DONE, counts)


def _require_steps_in_order(steps: Sequence[str]) -> None:
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"모르는 단계입니다: {unknown} (아는 단계: {list(STEPS)})")
    if not steps or list(steps) != [step for step in STEPS if step in steps]:
        raise ValueError(f"단계는 {list(STEPS)}의 순서대로, 겹치지 않게 하나 이상 고릅니다: {list(steps)}")


def run_steps(job: FilingsJob, steps: Sequence[str] = STEPS, *,
              now: Callable[[], datetime] = _utc_now) -> list[StepOutcome]:
    """고른 단계를 차례로 돌린다. 한 단계가 멈추면 뒤 단계는 건너뛴다."""
    _require_steps_in_order(steps)
    outcomes: list[StepOutcome] = []
    conn = connect(job.settings.db_file)
    try:
        for step in steps:
            earlier_step_stopped = bool(outcomes) and outcomes[-1].status != DONE
            if earlier_step_stopped:
                outcomes.append(StepOutcome(step, SKIPPED))
            else:
                outcomes.append(_run_one_step(job, conn, step, now))
    finally:
        conn.close()
    return outcomes


def all_done(outcomes: Sequence[StepOutcome]) -> bool:
    return all(outcome.status == DONE for outcome in outcomes)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _summarize(outcome: StepOutcome) -> str:
    """끝난 단계의 건수를 한 줄로."""
    counts = outcome.counts
    if outcome.step == COLLECT:
        return (f"받은 것 {counts['received']}, 새로 쓴 것 {counts['added']}, "
                f"이미 있던 것 {counts['skipped']}")
    if outcome.step == NORMALIZE:
        check = counts["check"]
        return f"원본 {check['raw_keys']} = 문서 {check['documents']} + 뺀 것 {check['excluded']}"
    return (f"공시 문서 {counts['documents']}건, 새로 붙인 것 {counts['labeled_new']}, "
            f"이미 붙어 있던 것 {counts['labeled_existing']}")


def _print_report(job: FilingsJob, outcomes: Sequence[StepOutcome]) -> None:
    period = f" ({job.first} ~ {job.last})" if job.first is not None else ""
    print(f"[한 바퀴] 자료: {DATASET_NAMES[job.dataset]}{period}")
    for outcome in outcomes:
        name = STEP_NAMES[outcome.step]
        if outcome.status == DONE:
            print(f"[한 바퀴] {name}: 끝남 — {_summarize(outcome)}")
        elif outcome.status == FAILED:
            print(f"[한 바퀴] {name}: 멈춤 — {outcome.error}")
        else:
            print(f"[한 바퀴] {name}: 건너뜀 (앞 단계가 멈춤)")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.filings_cycle",
                                     description="공시 한 바퀴(수집 → 정제 → 규칙 라벨)를 돌립니다.")
    parser.add_argument("--demo", action="store_true", help="견본 공시로 돌립니다 (인증키 필요 없음)")
    parser.add_argument("--from", dest="first", type=date.fromisoformat,
                        help="시작일 (YYYY-MM-DD, 접수일 기준)")
    parser.add_argument("--to", dest="last", type=date.fromisoformat,
                        help="종료일 (YYYY-MM-DD, 이날 포함)")
    args = parser.parse_args(argv)
    has_period = args.first is not None and args.last is not None
    if args.demo == has_period or (args.demo and (args.first or args.last)):
        parser.error("--demo 하나만 쓰거나, --from과 --to를 함께 씁니다")

    settings = load_settings(find_config_dir())
    job = plan_job(settings, DEMO if args.demo else REAL, args.first, args.last)
    outcomes = run_steps(job)
    _print_report(job, outcomes)
    return 0 if all_done(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
