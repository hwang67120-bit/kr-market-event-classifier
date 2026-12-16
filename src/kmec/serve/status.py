"""화면에 보여 줄 현황을 DB와 원본 파일에서 읽는다.

읽기만 한다. 아직 한 번도 돌리지 않은 자료 종류를 물어도 폴더나 DB를 만들지 않는다.
인증키는 있는지 없는지만 알려 주고, 값은 내보내지 않는다.
"""
import sqlite3

from kmec.collect.checks import raw_summary
from kmec.domain.categories import CategorySet, load_categories
from kmec.domain.settings import MissingSecret, Settings, secret
from kmec.label.rules import load_rules
from kmec.pipelines.collect import DART_KEY_NAME
from kmec.pipelines.filings_cycle import DATASET_NAMES, STEP_NAMES, STEP_RUN_KINDS, STEPS, settings_for
from kmec.pipelines.label_rules import FILING_SOURCE
from kmec.store.db import connect, count_documents, count_excluded
from kmec.store.labels import count_labels, count_labels_by_category, latest_labeled_documents
from kmec.store.runs import last_run

EVENTS_LIMIT = 100

# 단계의 상태 (화면에 보이는 것)
NEVER_RUN, RUNNING, DONE, FAILED = "never", "running", "done", "failed"
_STATE_OF_RUN_STATUS = {"running": RUNNING, "ok": DONE, "failed": FAILED}


def _has_dart_key(settings: Settings) -> bool:
    try:
        secret(DART_KEY_NAME, env_file=settings.env_file)
    except MissingSecret:
        return False
    return True


def _step_states(conn: sqlite3.Connection | None) -> list[dict]:
    """단계마다 가장 최근 실행이 어떻게 끝났는지. conn이 없으면 한 번도 돌리지 않은 것이다."""
    states = []
    for step in STEPS:
        run = last_run(conn, STEP_RUN_KINDS[step]) if conn is not None else None
        states.append({
            "step": step,
            "name": STEP_NAMES[step],
            "state": _STATE_OF_RUN_STATUS[run["status"]] if run else NEVER_RUN,
            "finished_at": run["finished_at"] if run else None,
            "error": run["error"] if run else None,
        })
    return states


def _counts(conn: sqlite3.Connection | None, data_settings: Settings, labeler: str) -> dict:
    raw = raw_summary(data_settings.raw_dir, FILING_SOURCE)["keys"]
    if conn is None:
        return {"raw": raw, "documents": 0, "excluded": 0, "labels": 0}
    return {
        "raw": raw,
        "documents": count_documents(conn, FILING_SOURCE),
        "excluded": count_excluded(conn, FILING_SOURCE),
        "labels": count_labels(conn, labeler),
    }


def _by_category(conn: sqlite3.Connection | None, labeler: str, categories: CategorySet) -> list[dict]:
    """범주 목록의 순서대로. 한 건도 없는 범주도 0으로 넣는다."""
    found = count_labels_by_category(conn, labeler) if conn is not None else {}
    return [{"key": key, "name": categories.get(key).name, "count": found.get(key, 0)}
            for key in categories.keys]


def _events(conn: sqlite3.Connection | None, labeler: str, categories: CategorySet,
            limit: int) -> list[dict]:
    """라벨이 붙은 공시를 최근 날짜부터."""
    if conn is None:
        return []
    return [{
        "date": labeled.document.pub_date.isoformat(),
        "company": labeled.document.corp_name,
        "stock_code": labeled.document.stock_code,
        "category": labeled.label.category,
        "category_name": categories.get(labeled.label.category).name,
        "title": labeled.document.title,
        "evidence": labeled.label.evidence,
    } for labeled in latest_labeled_documents(conn, labeler, FILING_SOURCE, limit)]


def read_status(settings: Settings, dataset: str, *, events_limit: int = EVENTS_LIMIT) -> dict:
    """그 자료 종류(견본·실제)의 현황. 모르는 자료 종류면 ValueError."""
    data_settings = settings_for(settings, dataset)
    categories = load_categories(settings.categories_file)
    labeler = load_rules(settings.rules_file, categories).labeler
    # DB가 없으면 만들지 않고 "아직 아무것도 없음"으로 답한다.
    conn = connect(data_settings.db_file) if data_settings.db_file.is_file() else None
    try:
        return {
            "dataset": dataset,
            "dataset_name": DATASET_NAMES[dataset],
            "has_api_key": _has_dart_key(settings),
            "labeler": labeler,
            "steps": _step_states(conn),
            "counts": _counts(conn, data_settings, labeler),
            "by_category": _by_category(conn, labeler, categories),
            "events": _events(conn, labeler, categories, events_limit),
        }
    finally:
        if conn is not None:
            conn.close()
