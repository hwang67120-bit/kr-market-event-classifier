from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from kmec.domain.document import Document
from kmec.domain.label import Label
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, add_document, connect
from kmec.store.labels import (
    add_label,
    count_labels,
    count_labels_by_category,
    get_label,
    most_common_titles,
)
from kmec.store.runs import start_run

# 아래 값은 모두 시험용으로 지어낸 것이다.
NOW = datetime(2026, 1, 6, 9, 0, tzinfo=timezone.utc)
RULE = "rule:v1"


def filing(number: int, title: str) -> Document:
    return Document(f"dart:20260102{number:06d}", "dart", "000001", "가나다전자", title, date(2026, 1, 2))


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


@pytest.fixture
def documents(conn):
    """문서 다섯 건: 유상증자 둘, 제목이 같은 사업보고서 둘, 분기보고서 하나."""
    made = [filing(1, "주요사항보고서(유상증자결정)"), filing(2, "[기재정정]주요사항보고서(유상증자결정)"),
            filing(3, "사업보고서"), filing(4, "사업보고서"), filing(5, "분기보고서")]
    for number, document in enumerate(made, 1):
        add_document(conn, document, f"20260102{number:06d}")
    return made


def label_for(document: Document, category: str, evidence=None, labeler=RULE) -> Label:
    return Label(document.doc_id, labeler, category, 1, evidence)


def test_a_label_can_be_added_and_read_back(conn, documents):
    label = label_for(documents[0], "financing", "유상증자")
    assert add_label(conn, label, NOW) is True
    assert get_label(conn, label.doc_id, RULE) == label
    assert get_label(conn, label.doc_id, "rule:v2") is None


def test_adding_the_same_label_again_changes_nothing(conn, documents):
    label = label_for(documents[0], "financing", "유상증자")
    add_label(conn, label, NOW)
    assert add_label(conn, label, NOW + timedelta(days=1)) is False
    assert count_labels(conn, RULE) == 1
    stored = conn.execute("SELECT created_at FROM label").fetchone()[0]
    assert stored == utc_stamp(NOW)             # 처음 붙인 시각이 그대로 남는다


@pytest.mark.parametrize("change", [{"category": "other"}, {"evidence": "무상증자"},
                                    {"evidence": None}, {"category_version": 2}])
def test_a_different_label_from_the_same_labeler_is_refused(conn, documents, change):
    label = label_for(documents[0], "financing", "유상증자")
    add_label(conn, label, NOW)
    with pytest.raises(Conflict):
        add_label(conn, replace(label, **change), NOW)
    assert get_label(conn, label.doc_id, RULE) == label   # 있던 것은 그대로


def test_another_labeler_can_label_the_same_document(conn, documents):
    add_label(conn, label_for(documents[0], "financing", "유상증자"), NOW)
    add_label(conn, label_for(documents[0], "other", labeler="rule:v2"), NOW)
    assert count_labels(conn, RULE) == 1 and count_labels(conn, "rule:v2") == 1


def test_a_label_needs_an_existing_document(conn, documents):
    with pytest.raises(ValueError):
        add_label(conn, Label("dart:20260102999999", RULE, "other", 1), NOW)


def test_a_label_can_point_at_the_run_that_made_it(conn, documents):
    run_id = start_run(conn, "label_rules", NOW)
    add_label(conn, label_for(documents[0], "other"), NOW, run_id)
    assert conn.execute("SELECT run_id FROM label").fetchone()[0] == run_id
    with pytest.raises(ValueError):
        add_label(conn, label_for(documents[1], "other"), NOW, run_id + 100)   # 없는 실행


def test_created_at_needs_a_timezone(conn, documents):
    with pytest.raises(ValueError):
        add_label(conn, label_for(documents[0], "other"), datetime(2026, 1, 6, 9, 0))
    assert count_labels(conn, RULE) == 0


def test_counts_by_category_are_per_labeler(conn, documents):
    add_label(conn, label_for(documents[0], "financing", "유상증자"), NOW)
    add_label(conn, label_for(documents[1], "financing", "유상증자"), NOW)
    add_label(conn, label_for(documents[2], "other"), NOW)
    add_label(conn, label_for(documents[2], "earnings", labeler="rule:v2"), NOW)
    assert count_labels_by_category(conn, RULE) == {"financing": 2, "other": 1}
    assert count_labels_by_category(conn, "rule:v2") == {"earnings": 1}
    assert count_labels_by_category(conn, "nobody") == {}


def test_most_common_titles_of_one_category(conn, documents):
    add_label(conn, label_for(documents[0], "financing", "유상증자"), NOW)
    for document in documents[2:]:
        add_label(conn, label_for(document, "other"), NOW)
    add_label(conn, label_for(documents[1], "other", labeler="rule:v2"), NOW)   # 다른 라벨러의 것은 세지 않는다
    assert most_common_titles(conn, RULE, "other", 10) == [("사업보고서", 2), ("분기보고서", 1)]
    assert most_common_titles(conn, RULE, "other", 1) == [("사업보고서", 2)]
    assert most_common_titles(conn, RULE, "other", 0) == []
    assert most_common_titles(conn, RULE, "legal", 10) == []
