"""테마 확인: 테마 칸으로 간 뉴스가 그 테마의 기사가 맞는지 다른 모델에 한 번 더 묻고, 결과를 저장한다
(docs/design.md 22번).

    python -m kmec.pipelines.confirm_theme
    python -m kmec.pipelines.confirm_theme --rejected

저장소 폴더에서 실행한다. LLM 서버(Ollama)가 켜져 있어야 한다.
label_theme 명령이 테마 라벨을 다 붙인 뒤 이것을 이어서 돌리므로, 따로 실행할 일은 확인만 다시 할 때뿐이다.

- 묻는 뉴스: 지금 설정의 라벨러가 테마 칸으로 보낸 뉴스. "관계없음"으로 간 뉴스와 답을 읽지 못한 뉴스는 묻지 않는다.
- 묻는 곳: 확인하는 모델(configs/base.toml 의 theme.confirm_model). 칸을 고른 모델과 다른 모델이다.
  그 뉴스가 간 칸의 테마를 두고 예/아니오 물음을 묻는다.
- 결과는 셋 가운데 하나다: 확인됨, 걸러짐, 답을 읽지 못함. 대화(theme_chat)는 확인된 뉴스만 보여 준다.
- 테마 라벨은 고치지도 지우지도 않는다. 걸러진 뉴스도 테마 라벨과 결과가 남아, --rejected 로 볼 수 있다.
- 뉴스마다 결과를 바로 저장한다. 중간에 끊겨도 남고, 다시 실행하면 남은 것부터 이어서 한다.
- --rejected: LLM에 묻지 않고, 걸러진 뉴스를 보여 준다.

끝나는 값: 0 = 끝까지 확인했음, 1 = LLM 서버 문제로 확인하다가 멈췄음, 2 = 시작하지 못했음.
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
from kmec.domain.themes import REJECTED, VERDICT_NAMES, VERDICTS, ThemeConfirmation
from kmec.label.theme_llm import ThemeConfirmer
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.label_llm import STOPS, ask_until_answered, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_ask import (
    DEFAULT_TRAPS,
    configured_confirmer,
    configured_labeler,
    open_confirmer,
    read_theme_choices,
)
from kmec.store.db import connect, transaction
from kmec.store.runs import Run, current_commit, last_run, record_run
from kmec.store.theme_confirmations import (
    add_theme_confirmation,
    count_documents_to_confirm,
    count_verdicts_by_bucket,
    documents_to_confirm,
    documents_with_verdict,
)

RUN_KIND = "confirm_theme"
TAG = "[테마 확인]"
CONFIRMED_ALL, STOPPED_MIDWAY, NOT_STARTED = 0, 1, 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _run_conditions(settings: Settings, confirmer: ThemeConfirmer, labeler: str, limit: int | None) -> dict:
    """실행 기록에 남기는 조건. 결과가 달라질 수 있는 것을 모두 적는다."""
    llm = settings.confirm_llm
    return {"source": NEWS_SOURCE, "labeler": labeler, "confirmer": confirmer.name,
            "theme_group": confirmer.theme_group, "limit": limit, "model": llm.model,
            "yes_no_prompt_version": confirmer.prompt.version,
            "yes_no_prompt_fingerprint": confirmer.prompt.fingerprint,
            "first_question": llm.first_question, "num_ctx": llm.num_ctx,
            "max_output_tokens": llm.max_output_tokens}


def _save_confirmation(conn: sqlite3.Connection, run: Run, confirmation: ThemeConfirmation,
                       created_at: datetime) -> None:
    """테마 확인 한 건을 바로 저장하고, 실행 기록의 건수를 올린다."""
    with transaction(conn):
        add_theme_confirmation(conn, confirmation, created_at, run.run_id)
    run.counts["asked"] += 1
    run.counts[confirmation.verdict] += 1


def confirm_news_themes(settings: Settings, conn: sqlite3.Connection, confirmer: ThemeConfirmer, *,
                        limit: int | None = None, now: Callable[[], datetime] = _utc_now,
                        sleep: Callable[[float], None] = time.sleep,
                        timer: Callable[[], float] = time.monotonic) -> dict:
    """테마 칸으로 간 뉴스 가운데 이 확인하는 모델의 테마 확인이 없는 것에 묻는다. limit을 주면 그만큼만."""
    labeler = configured_labeler(settings)
    confirmations_of = (confirmer.theme_group, labeler, confirmer.name, NEWS_SOURCE)
    with record_run(conn, RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=_run_conditions(settings, confirmer, labeler, limit), clock=now) as run:
        counts = run.counts
        counts.update(asked=0, seconds=0.0, **dict.fromkeys(VERDICTS, 0))
        # 모델의 지문은 서버에 물어야 알 수 있어서, 시작할 때 적는 조건이 아니라 여기에 둔다.
        counts["model_digest"] = require_model(confirmer.client)
        started = timer()
        for document, bucket in documents_to_confirm(conn, *confirmations_of, limit):
            verdict = ask_until_answered(partial(confirmer.verdict, document.title, bucket),
                                         settings.confirm_llm, sleep)
            confirmation = ThemeConfirmation(document.doc_id, confirmer.theme_group, labeler, confirmer.name,
                                             verdict)
            _save_confirmation(conn, run, confirmation, now())
            counts["seconds"] = round(timer() - started, 2)
        counts["remaining"] = count_documents_to_confirm(conn, *confirmations_of)
        counts["by_bucket"] = count_verdicts_by_bucket(conn, *confirmations_of)
        return dict(counts)


@dataclass(frozen=True, slots=True)
class ThemeConfirmingResult:
    """테마 확인을 한 번 돌린 결과."""
    labeler: str              # 확인을 받은 테마 라벨의 라벨러
    confirmer: str            # 확인한 쪽의 이름
    themes: tuple[str, ...]   # 묶음의 테마 칸 (적힌 순서)
    counts: dict              # 물은 건수 등. 멈췄으면 멈추기 전까지의 것
    stop_reason: str | None   # LLM 쪽 문제로 확인하다가 멈췄으면 그 이유. 끝까지 갔으면 None


def run_theme_confirming(settings: Settings, *, traps_number: int = DEFAULT_TRAPS,
                         limit: int | None = None) -> ThemeConfirmingResult:
    """설정대로 확인하는 모델을 열어, 테마 칸으로 간 뉴스에 테마 확인을 붙인다.

    시작도 하지 못하면(LLM 서버에 닿지 못함, 확인하는 모델이 없음) STOPS를 올린다.
    확인하다가 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    confirmer = open_confirmer(settings, traps_number=traps_number)
    themes = read_theme_choices(settings, traps_number).themes
    conn = connect(settings.db_file)
    try:
        try:
            counts, stop_reason = confirm_news_themes(settings, conn, confirmer, limit=limit), None
        except STOPS as error:
            counts, stop_reason = last_run(conn, RUN_KIND)["counts"], str(error)
        return ThemeConfirmingResult(configured_labeler(settings), confirmer.name, themes, counts, stop_reason)
    finally:
        conn.close()


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _verdict_counts_text(counts: dict[str, int]) -> str:
    """결과별 건수를 한 줄로. 예: 확인됨 3건, 걸러짐 2건, 답을 읽지 못함 0건"""
    return ", ".join(f"{VERDICT_NAMES[verdict]} {counts.get(verdict, 0)}건" for verdict in VERDICTS)


def _print_condition(result: ThemeConfirmingResult) -> None:
    print(f"{TAG} 확인한 쪽 {result.confirmer}, 확인을 받는 라벨러 {result.labeler}, 출처 {NEWS_SOURCE}")


def _print_report(result: ThemeConfirmingResult) -> None:
    counts = result.counts
    asked, seconds = counts["asked"], counts["seconds"]
    per_document = f"건당 {seconds / asked:.2f}초" if asked else "건당 시간 없음"
    _print_condition(result)
    print(f"{TAG} 이번에 물은 것 {asked}건 ({_verdict_counts_text(counts)}), 아직 묻지 않은 것 {counts['remaining']}건")
    print(f"{TAG} 걸린 시간 {seconds:.1f}초 ({per_document})")
    print(f"{TAG} 칸별 결과 (이 확인하는 모델이 지금까지 낸 것)")
    for theme in result.themes:
        print(f"{TAG}   {theme}: {_verdict_counts_text(counts['by_bucket'].get(theme, {}))}")


def _print_stop(result: ThemeConfirmingResult) -> None:
    _print_condition(result)
    print(f"{TAG} 멈춤: {result.stop_reason}")
    print(f"{TAG} 멈추기 전에 물어서 저장한 것 {result.counts.get('asked', 0)}건")


def confirm_and_report(settings: Settings, *, traps_number: int, limit: int | None = None) -> int:
    """테마 확인을 돌리고 실행 화면에 적은 뒤, 끝나는 값을 돌려준다. label_theme 명령도 이것을 쓴다."""
    try:
        result = run_theme_confirming(settings, traps_number=traps_number, limit=limit)
    except STOPS as error:
        print(f"{TAG} 시작하지 못함: {error}")
        return NOT_STARTED
    if result.stop_reason is not None:
        _print_stop(result)
        return STOPPED_MIDWAY
    _print_report(result)
    return CONFIRMED_ALL


def show_rejected(settings: Settings, *, traps_number: int) -> int:
    """걸러진 뉴스를 실행 화면에 적는다. LLM에 묻지 않고, DB가 없으면 만들지 않는다."""
    theme_group = read_theme_choices(settings, traps_number).theme_group
    labeler, confirmer = configured_labeler(settings), configured_confirmer(settings)
    rejected = []
    if settings.db_file.is_file():
        conn = connect(settings.db_file)
        try:
            rejected = documents_with_verdict(conn, theme_group, labeler, confirmer, NEWS_SOURCE, REJECTED)
        finally:
            conn.close()
    print(f"{TAG} 확인한 쪽 {confirmer}, 확인을 받는 라벨러 {labeler}: 걸러진 뉴스 {len(rejected)}건")
    for document, bucket in rejected:
        print(f"{TAG}   [{bucket}] {document.pub_date.isoformat()} {document.corp_name} | {document.title}")
    return CONFIRMED_ALL


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.confirm_theme",
        description="테마 칸으로 간 뉴스가 그 테마의 기사가 맞는지 확인하는 모델에 한 번 더 묻습니다.")
    parser.add_argument("--limit", type=int, default=None,
                        help="이번에 몇 건까지 물을지 (적지 않으면 남은 것 모두)")
    parser.add_argument("--traps", type=int, default=DEFAULT_TRAPS, metavar="번호",
                        help=f"묶음을 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml, 기본 {DEFAULT_TRAPS})")
    parser.add_argument("--rejected", action="store_true", help="LLM에 묻지 않고, 걸러진 뉴스를 보여 줍니다")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    try:
        if args.rejected:
            return show_rejected(settings, traps_number=args.traps)
        return confirm_and_report(settings, traps_number=args.traps, limit=args.limit)
    except (InvalidSettings, InvalidThemeTraps) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_STARTED


if __name__ == "__main__":
    sys.exit(main())
