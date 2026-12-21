"""뉴스 제목에 테마 라벨을 붙여 저장한다 (docs/design.md 18번).

    python -m kmec.pipelines.label_theme
    python -m kmec.pipelines.label_theme --limit 50

저장소 폴더에서 실행한다. LLM 서버(Ollama)가 켜져 있어야 한다.

테마 라벨: 뉴스 제목 하나가 묶음의 어느 칸으로 갔는지 적어 둔 것. 대화(theme_chat)가 이것을 읽어 찾는다.

- 제목마다 칸 고르기 물음을 한 번 묻고, 고른 칸을 바로 저장한다. 중간에 끊겨도 붙인 것은 남고,
  다시 실행하면 남은 것부터 이어서 한다.
- 이미 붙인 제목은 다시 묻지 않는다. 묶음의 칸(이름, 설명)이나 모델, 프롬프트 판이 바뀌면 다른 묶음,
  다른 라벨러가 되어 처음부터 새로 붙인다. 예전에 붙인 것은 지우지 않는다.
- 문서를 빼지 않는다. "관계없음"으로 간 제목도, 답을 읽지 못한 제목도 그대로 적어 둔다.
- 칸은 테마 함정 파일에 적힌 묶음에서 읽는다 (--traps, 기본 1). 실제로 쓸 묶음은 아직 정하지 않았다.
- 끝까지 붙였으면 테마 확인(confirm_theme)을 이어서 돌린다. 테마 칸으로 간 뉴스가 그 테마의 기사가 맞는지
  확인하는 모델에 한 번 더 묻는 일이다 (docs/design.md 22번). 대화는 확인까지 된 뉴스만 보여 준다.

끝나는 값: 0 = 끝까지 붙이고 확인했음, 1 = LLM 서버 문제로 붙이거나 확인하다가 멈췄음, 2 = 시작하지 못했음.
"""
import argparse
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.theme_traps import InvalidThemeTraps
from kmec.domain.themes import UNREAD_BUCKET, ThemeLabel
from kmec.label.llm import prompt_fingerprint
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.confirm_theme import confirm_and_report
from kmec.pipelines.label_llm import STOPS, ask_until_answered, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_ask import DEFAULT_TRAPS, ThemeAsker, TitleAnswer, open_asker
from kmec.store.db import connect, transaction
from kmec.store.runs import Run, current_commit, last_run, record_run
from kmec.store.theme_labels import (
    add_theme_label,
    count_documents_without_theme_label,
    count_theme_labels_by_bucket,
    documents_without_theme_label,
)

RUN_KIND = "label_theme"
TAG = "[테마 라벨]"
UNREAD_BUCKET_NAME = "답을 읽지 못함"
LABELED_ALL, STOPPED_MIDWAY, NOT_STARTED = 0, 1, 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def bucket_to_store(answer: TitleAnswer, asker: ThemeAsker) -> str:
    """저장할 칸. 모델의 답이 정해 둔 칸이 아니면(답을 읽지 못함) UNREAD_BUCKET으로 적는다."""
    return answer.bucket if answer.bucket in asker.choices.buckets else UNREAD_BUCKET


def _run_conditions(settings: Settings, asker: ThemeAsker, limit: int | None) -> dict:
    """실행 기록에 남기는 조건. 결과가 달라질 수 있는 것을 모두 적는다."""
    llm = settings.llm
    return {"source": NEWS_SOURCE, "labeler": asker.labeler, "theme_group": asker.theme_group,
            "traps_file": asker.choices.traps_file, "buckets": list(asker.choices.buckets),
            "limit": limit, "model": llm.model, "bucket_prompt_version": asker.bucket_prompt_version,
            "question_fingerprint": prompt_fingerprint(asker.bucket.system, asker.bucket.user),
            "first_question": llm.first_question, "num_ctx": llm.num_ctx,
            "max_output_tokens": llm.max_output_tokens}


def _save_label(conn: sqlite3.Connection, run: Run, label: ThemeLabel, created_at: datetime) -> None:
    """테마 라벨 한 건을 바로 저장하고, 실행 기록의 건수를 올린다."""
    with transaction(conn):
        add_theme_label(conn, label, created_at, run.run_id)
    run.counts["labeled"] += 1
    if label.bucket == UNREAD_BUCKET:
        run.counts["parse_fail"] += 1


def _count_for_every_bucket(conn: sqlite3.Connection, asker: ThemeAsker) -> dict[str, int]:
    """묶음의 칸 순서대로, 0건인 칸도 넣어 돌려준다. 끝에 "관계없음"과 '답을 읽지 못함'이 붙는다."""
    found = count_theme_labels_by_bucket(conn, asker.theme_group, asker.labeler, NEWS_SOURCE)
    return {bucket: found.get(bucket, 0) for bucket in (*asker.choices.buckets, UNREAD_BUCKET)}


def label_news_themes(settings: Settings, conn: sqlite3.Connection, asker: ThemeAsker, *,
                      limit: int | None = None, now: Callable[[], datetime] = _utc_now,
                      sleep: Callable[[float], None] = time.sleep,
                      timer: Callable[[], float] = time.monotonic) -> dict:
    """저장된 뉴스 가운데 이 묶음, 이 라벨러의 테마 라벨이 없는 것에 붙인다. limit을 주면 그만큼만."""
    theme_group, labeler = asker.theme_group, asker.labeler
    with record_run(conn, RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=_run_conditions(settings, asker, limit), clock=now) as run:
        counts = run.counts
        counts.update(labeled=0, parse_fail=0, seconds=0.0)
        # 모델의 지문은 서버에 물어야 알 수 있어서, 시작할 때 적는 조건이 아니라 여기에 둔다.
        counts["model_digest"] = require_model(asker.client)
        started = timer()
        for document in documents_without_theme_label(conn, theme_group, labeler, NEWS_SOURCE, limit):
            answer = ask_until_answered(partial(asker.answer, document.title), settings.llm, sleep)
            label = ThemeLabel(document.doc_id, theme_group, labeler, bucket_to_store(answer, asker))
            _save_label(conn, run, label, now())
            counts["seconds"] = round(timer() - started, 2)
        counts["remaining"] = count_documents_without_theme_label(conn, theme_group, labeler, NEWS_SOURCE)
        counts["by_bucket"] = _count_for_every_bucket(conn, asker)
        return dict(counts)


@dataclass(frozen=True, slots=True)
class ThemeLabelingResult:
    """테마 라벨을 한 번 돌린 결과."""
    labeler: str
    theme_group: str
    traps_file: str           # 묶음을 읽어 온 테마 함정 파일의 이름
    counts: dict              # 붙인 건수 등. 멈췄으면 멈추기 전까지의 것
    stop_reason: str | None   # LLM 쪽 문제로 붙이다가 멈췄으면 그 이유. 끝까지 갔으면 None


def run_theme_labeling(settings: Settings, *, traps_number: int = DEFAULT_TRAPS,
                       limit: int | None = None) -> ThemeLabelingResult:
    """설정대로 물을 것을 만들어 뉴스에 테마 라벨을 붙인다.

    시작도 하지 못하면(LLM 서버에 닿지 못함, 모델이 없음) STOPS를 올린다.
    붙이다가 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    asker = open_asker(settings, traps_number=traps_number)
    conn = connect(settings.db_file)
    try:
        try:
            counts, stop_reason = label_news_themes(settings, conn, asker, limit=limit), None
        except STOPS as error:
            counts, stop_reason = last_run(conn, RUN_KIND)["counts"], str(error)
        return ThemeLabelingResult(asker.labeler, asker.theme_group, asker.choices.traps_file,
                                   counts, stop_reason)
    finally:
        conn.close()


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _print_condition(result: ThemeLabelingResult) -> None:
    print(f"{TAG} 라벨러 {result.labeler}, 묶음 {result.theme_group} ({result.traps_file}), 출처 {NEWS_SOURCE}")


def _print_report(result: ThemeLabelingResult) -> None:
    counts = result.counts
    labeled, seconds = counts["labeled"], counts["seconds"]
    per_document = f"건당 {seconds / labeled:.2f}초" if labeled else "건당 시간 없음"
    _print_condition(result)
    print(f"{TAG} 이번에 붙인 것 {labeled}건, 그중 답을 읽지 못한 것 {counts['parse_fail']}건, "
          f"아직 안 붙인 것 {counts['remaining']}건")
    print(f"{TAG} 걸린 시간 {seconds:.1f}초 ({per_document})")
    print(f"{TAG} 칸별 건수 (이 묶음에서 이 라벨러가 지금까지 붙인 것)")
    for bucket, count in counts["by_bucket"].items():
        print(f"{TAG}   {UNREAD_BUCKET_NAME if bucket == UNREAD_BUCKET else bucket}: {count}건")


def _print_stop(result: ThemeLabelingResult) -> None:
    _print_condition(result)
    print(f"{TAG} 멈춤: {result.stop_reason}")
    print(f"{TAG} 멈추기 전에 붙여서 저장한 것 {result.counts.get('labeled', 0)}건")


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.label_theme",
                                     description="뉴스 제목에 테마 라벨을 붙여 저장하고, 테마 칸으로 간 뉴스에 테마 확인을 이어서 붙입니다.")
    parser.add_argument("--limit", type=int, default=None,
                        help="이번에 몇 건까지 붙일지 (적지 않으면 남은 것 모두)")
    parser.add_argument("--traps", type=int, default=DEFAULT_TRAPS, metavar="번호",
                        help=f"묶음을 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml, 기본 {DEFAULT_TRAPS})")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    try:
        result = run_theme_labeling(settings, traps_number=args.traps, limit=args.limit)
    except (InvalidSettings, InvalidThemeTraps) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_STARTED
    except STOPS as error:
        print(f"{TAG} 시작하지 못함: {error}")
        return NOT_STARTED
    if result.stop_reason is not None:
        _print_stop(result)
        return STOPPED_MIDWAY
    _print_report(result)
    return confirm_and_report(settings, traps_number=args.traps)


if __name__ == "__main__":
    sys.exit(main())
