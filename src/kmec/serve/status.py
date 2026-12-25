"""화면에 보여 줄 현황을 DB와 원본 파일에서 읽는다.

읽기만 한다. 아직 한 번도 돌리지 않은 자료 종류를 물어도 폴더나 DB를 만들지 않는다.
Ollama에도 묻지 않는다. LLM 라벨의 현황은 설정과 DB에 있는 것만으로 답한다.
인증키는 있는지 없는지만 알려 주고, 값은 내보내지 않는다.
"""
import sqlite3

from kmec.collect.checks import raw_summary
from kmec.domain.categories import PARSE_FAIL, CategorySet, load_categories
from kmec.domain.label import Label
from kmec.domain.settings import MissingSecret, Settings, secret
from kmec.label.llm import labeler_name
from kmec.label.rules import load_rules
from kmec.pipelines.collect import DART_KEY_NAME
from kmec.pipelines.filings_cycle import DATASET_NAMES, STEP_NAMES, STEP_RUN_KINDS, STEPS, settings_for
from kmec.pipelines.label_llm import RUN_KIND as LLM_RUN_KIND
from kmec.pipelines.label_rules import FILING_SOURCE
from kmec.store.db import connect, count_documents, count_excluded
from kmec.store.labels import (
    LabeledDocument,
    count_agreement,
    count_documents_without_label,
    count_labels,
    count_labels_by_category,
    labels_by_document,
    latest_labeled_documents,
)
from kmec.store.runs import last_run

EVENTS_LIMIT = 100
# 화면의 "LLM 라벨" 단추를 한 번 눌렀을 때 붙이는 건수. 한 번 누르고 오래 기다리지 않게 한다.
LLM_LABELS_PER_CLICK = 50
PARSE_FAIL_NAME = "답을 읽지 못함"

# 단계의 상태 (화면에 보이는 것)
NEVER_RUN, RUNNING, DONE, FAILED = "never", "running", "done", "failed"
_STATE_OF_RUN_STATUS = {"running": RUNNING, "ok": DONE, "failed": FAILED}


def _has_dart_key(settings: Settings) -> bool:
    try:
        secret(DART_KEY_NAME, env_file=settings.env_file)
    except MissingSecret:
        return False
    return True


def _last_run_state(conn: sqlite3.Connection | None, run_kind: str) -> dict:
    """그 종류의 가장 최근 실행이 어떻게 끝났는지. conn이 없으면 한 번도 돌리지 않은 것이다."""
    run = last_run(conn, run_kind) if conn is not None else None
    return {
        "state": _STATE_OF_RUN_STATUS[run["status"]] if run else NEVER_RUN,
        "finished_at": run["finished_at"] if run else None,
        "error": run["error"] if run else None,
    }


def _step_states(conn: sqlite3.Connection | None) -> list[dict]:
    return [{"step": step, "name": STEP_NAMES[step], **_last_run_state(conn, STEP_RUN_KINDS[step])}
            for step in STEPS]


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


def _llm(conn: sqlite3.Connection | None, settings: Settings, llm_labeler: str,
         rule_labeler: str) -> dict:
    """LLM 라벨의 현황: 어떤 모델로, 몇 건을 붙였고, 몇 건이 남았고, 규칙 라벨과 몇 건이 같은가."""
    counts = {"labels": 0, "parse_fail": 0, "remaining": 0, "same_as_rules": 0, "compared": 0}
    if conn is not None:
        same, compared = count_agreement(conn, llm_labeler, rule_labeler)
        counts = {
            "labels": count_labels(conn, llm_labeler),
            "parse_fail": count_labels_by_category(conn, llm_labeler).get(PARSE_FAIL, 0),
            "remaining": count_documents_without_label(conn, llm_labeler, FILING_SOURCE),
            "same_as_rules": same,
            "compared": compared,
        }
    return {"labeler": llm_labeler, "model": settings.llm.model, "server": settings.llm.base_url,
            "labels_per_click": LLM_LABELS_PER_CLICK,
            **_last_run_state(conn, LLM_RUN_KIND), **counts}


def _category_name(categories: CategorySet, key: str) -> str:
    return PARSE_FAIL_NAME if key == PARSE_FAIL else categories.get(key).name


def _event(labeled: LabeledDocument, llm_label: Label | None, categories: CategorySet) -> dict:
    """사건 목록의 한 줄. LLM 라벨이 아직 없으면 그 칸은 비운다."""
    document, rule_label = labeled.document, labeled.label
    return {
        "date": document.pub_date.isoformat(),
        "company": document.corp_name,
        "stock_code": document.stock_code,
        "category": rule_label.category,
        "category_name": _category_name(categories, rule_label.category),
        "llm_category": llm_label.category if llm_label else None,
        "llm_category_name": _category_name(categories, llm_label.category) if llm_label else None,
        "title": document.title,
        "evidence": rule_label.evidence,
    }


def _events(conn: sqlite3.Connection | None, rule_labeler: str, llm_labeler: str,
            categories: CategorySet, limit: int) -> list[dict]:
    """규칙 라벨이 붙은 공시를 최근 날짜부터. 같은 공시의 LLM 라벨을 나란히 싣는다."""
    if conn is None:
        return []
    listed = latest_labeled_documents(conn, rule_labeler, FILING_SOURCE, limit)
    llm_labels = labels_by_document(conn, llm_labeler, [labeled.document.doc_id for labeled in listed])
    return [_event(labeled, llm_labels.get(labeled.document.doc_id), categories) for labeled in listed]


def read_status(settings: Settings, dataset: str, *, events_limit: int = EVENTS_LIMIT) -> dict:
    """그 자료 종류(견본·실제)의 현황. 모르는 자료 종류면 ValueError."""
    data_settings = settings_for(settings, dataset)
    categories = load_categories(settings.categories_file)
    labeler = load_rules(settings.rules_file, categories).labeler
    llm_labeler = labeler_name(settings.llm.model, settings.llm.prompt_version)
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
            "llm": _llm(conn, settings, llm_labeler, labeler),
            "events": _events(conn, labeler, llm_labeler, categories, events_limit),
        }
    finally:
        if conn is not None:
            conn.close()
