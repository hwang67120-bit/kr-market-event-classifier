"""공시 문서에 규칙 라벨을 붙이고, 범주별 건수를 보여 준다.

    python -m kmec.pipelines.label_rules
    python -m kmec.pipelines.label_rules --top 50

저장소 폴더에서 실행한다. 인터넷을 쓰지 않는다. 몇 번을 다시 돌려도 결과가 같다.
규칙(configs/label_rules.toml)을 고치고 version을 올리지 않았으면, 이미 붙은 라벨과 어긋나는 순간 멈춘다.
"""
import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from kmec.domain.categories import CategorySet, load_categories
from kmec.domain.document import Document
from kmec.domain.label import Label
from kmec.domain.settings import Settings, find_config_dir, load_settings
from kmec.label.rules import RuleSet, load_rules
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import Conflict, connect, iter_documents, transaction
from kmec.store.labels import add_label, count_labels, count_labels_by_category, most_common_titles
from kmec.store.runs import current_commit, record_run

FILING_SOURCE = "dart"   # 규칙 라벨은 공시에만 붙인다. 뉴스 제목은 LLM이 붙인다.
RUN_KIND = "label_rules"


class RulesChangedWithoutNewVersion(RuntimeError):
    """규칙의 결과가 이미 붙은 라벨과 다르다. 규칙을 고쳤으면 version을 올려야 한다."""


class LabelCountMismatch(RuntimeError):
    """공시 문서 수와 이 라벨러의 라벨 수가 다르다."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _count_for_every_category(conn: sqlite3.Connection, labeler: str,
                              categories: CategorySet) -> dict[str, int]:
    """범주 목록의 순서대로, 한 건도 없는 범주도 0으로 넣어 돌려준다."""
    found = count_labels_by_category(conn, labeler)
    return {key: found.get(key, 0) for key in categories.keys}


def _label_one_filing(conn: sqlite3.Connection, document: Document, rules: RuleSet,
                      created_at: datetime, run_id: int) -> bool:
    """공시 한 건에 규칙 라벨을 붙인다. 새로 붙였으면 True, 같은 라벨이 이미 있었으면 False."""
    match = rules.match(document.title)
    label = Label(document.doc_id, rules.labeler, match.category, rules.category_version,
                  evidence=match.keyword)
    try:
        return add_label(conn, label, created_at, run_id)
    except Conflict as error:
        raise RulesChangedWithoutNewVersion(
            f"{error}. 규칙을 고쳤으면 configs/label_rules.toml의 version을 올리세요."
        ) from error


def label_filings_by_rules(settings: Settings, conn: sqlite3.Connection, categories: CategorySet,
                           rules: RuleSet, *, now: Callable[[], datetime] = _utc_now) -> dict:
    """공시 문서 전부에 규칙 라벨을 붙인다. 이미 같은 라벨이 있는 문서는 그대로 둔다.

    한 묶음으로 넣는다. 중간에 오류가 나면 이번에 붙인 것은 모두 취소된다.
    """
    labeler = rules.labeler
    config = {"source": FILING_SOURCE, "labeler": labeler, "rules_version": rules.version,
              "category_version": rules.category_version}
    with record_run(conn, RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=config, clock=now) as run:
        counts = run.counts
        counts.update(documents=0, labeled_new=0, labeled_existing=0)
        documents = list(iter_documents(conn, source=FILING_SOURCE))
        created_at = now()
        with transaction(conn):
            for document in documents:
                is_new = _label_one_filing(conn, document, rules, created_at, run.run_id)
                counts["documents"] += 1
                counts["labeled_new" if is_new else "labeled_existing"] += 1
        labels = count_labels(conn, labeler)
        if labels != len(documents):
            raise LabelCountMismatch(f"공시 문서 {len(documents)}건 ≠ {labeler}의 라벨 {labels}건")
        counts["by_category"] = _count_for_every_category(conn, labeler, categories)
        return dict(counts)


def _share(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "-"


def _print_report(categories: CategorySet, rules: RuleSet, counts: dict,
                  unmatched_titles: list[tuple[str, int]]) -> None:
    total = counts["documents"]
    print(f"[규칙 라벨] 라벨러 {rules.labeler} (범주 {rules.category_version}판), 공시 문서 {total}건")
    print(f"[규칙 라벨] 이번에 새로 붙인 것 {counts['labeled_new']}, "
          f"이미 붙어 있던 것 {counts['labeled_existing']}")
    print("[규칙 라벨] 범주별 건수")
    for key, count in counts["by_category"].items():
        print(f"[규칙 라벨]   {categories.get(key).name} ({key}): {count}건 ({_share(count, total)})")
    fallback_name = categories.get(rules.fallback).name
    print(f"[규칙 라벨] {fallback_name}로 간 제목 가운데 많은 것 (위에서 {len(unmatched_titles)}개)")
    for title, count in unmatched_titles:
        print(f"[규칙 라벨]   {count}건  {title}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.label_rules",
                                     description="공시 문서에 규칙 라벨을 붙이고 범주별 건수를 보여 줍니다.")
    parser.add_argument("--top", type=int, default=20,
                        help="아무 규칙에도 걸리지 않은 제목을 많은 순으로 몇 개 보여 줄지 (기본 20)")
    args = parser.parse_args(argv)
    if args.top < 0:
        parser.error("--top은 0 이상이어야 합니다")

    settings = load_settings(find_config_dir())
    categories = load_categories(settings.categories_file)
    rules = load_rules(settings.rules_file, categories)
    conn = connect(settings.db_file)
    try:
        counts = label_filings_by_rules(settings, conn, categories, rules)
        unmatched_titles = most_common_titles(conn, rules.labeler, rules.fallback, args.top)
    finally:
        conn.close()
    _print_report(categories, rules, counts, unmatched_titles)
    return 0


if __name__ == "__main__":
    sys.exit(main())
