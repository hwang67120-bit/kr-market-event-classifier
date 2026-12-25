from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.label import Label
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, add_document, connect
from kmec.store.labels import (
    add_label,
    count_labels,
    count_agreement,
    count_documents_without_label,
    count_labels_by_category,
    documents_with_label,
    documents_without_label,
    get_label,
    labels_by_document,
    latest_labeled_documents,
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


# ── 라벨이 붙은 문서를 최근 것부터 ────────────────────────────────────────────

def dated_filing(number: int, day: date) -> Document:
    return Document(f"dart:{day:%Y%m%d}{number:06d}", "dart", "000001", "가나다전자", "사업보고서", day)


@pytest.fixture
def three_days(conn):
    """사흘에 걸친 공시 네 건. 모두 규칙 라벨이 붙어 있다."""
    made = [dated_filing(1, date(2026, 1, 2)), dated_filing(2, date(2026, 1, 5)),
            dated_filing(3, date(2026, 1, 5)), dated_filing(4, date(2026, 1, 3))]
    for document in made:
        add_document(conn, document, document.doc_id.removeprefix("dart:"))
        add_label(conn, label_for(document, "other"), NOW)
    return made


def test_latest_labeled_documents_come_newest_first(conn, three_days):
    first, second, third, fourth = three_days
    found = latest_labeled_documents(conn, RULE, "dart", 10)
    assert [labeled.document for labeled in found] == [third, second, fourth, first]


def test_latest_labeled_documents_carry_the_document_and_its_label(conn, documents):
    label = label_for(documents[0], "financing", "유상증자")
    add_label(conn, label, NOW)
    (found,) = latest_labeled_documents(conn, RULE, "dart", 10)
    assert (found.document, found.label) == (documents[0], label)


def test_latest_labeled_documents_stop_at_the_limit(conn, three_days):
    assert len(latest_labeled_documents(conn, RULE, "dart", 2)) == 2
    assert latest_labeled_documents(conn, RULE, "dart", 0) == []


def test_latest_labeled_documents_skip_documents_without_this_labelers_label(conn, documents):
    add_label(conn, label_for(documents[0], "financing"), NOW)
    add_label(conn, label_for(documents[1], "other", labeler="llm:test:p1"), NOW)
    found = latest_labeled_documents(conn, RULE, "dart", 10)
    assert [labeled.document for labeled in found] == [documents[0]]


def test_latest_labeled_documents_keep_to_one_source(conn, documents):
    news = Document(news_doc_id("000001", "https://news.example.com/1"), "news", "000001", "가나다전자",
                    "가나다전자, 신제품 공개", date(2026, 1, 9))
    add_document(conn, news, "https://news.example.com/1")
    add_label(conn, label_for(news, "other"), NOW)
    add_label(conn, label_for(documents[0], "financing"), NOW)
    assert [labeled.document for labeled in latest_labeled_documents(conn, RULE, "dart", 10)] == [documents[0]]
    assert [labeled.document for labeled in latest_labeled_documents(conn, RULE, "news", 10)] == [news]


# ── 아직 라벨이 없는 문서 ─────────────────────────────────────────────────────

LLM = "llm:fake:p1"


def test_documents_without_label_come_oldest_first(conn, three_days):
    waiting = documents_without_label(conn, LLM, "dart")
    assert [d.pub_date for d in waiting] == sorted(d.pub_date for d in three_days)
    assert count_documents_without_label(conn, LLM, "dart") == len(three_days)


def test_documents_of_one_day_come_in_document_number_order(conn, documents):
    assert [d.doc_id for d in documents_without_label(conn, LLM, "dart")] == [d.doc_id for d in documents]


def test_a_labeled_document_is_no_longer_waiting(conn, documents):
    add_label(conn, Label(documents[0].doc_id, LLM, "other", 1), NOW)
    add_label(conn, Label(documents[2].doc_id, LLM, "parse_fail", 1), NOW)   # 읽지 못한 답도 붙은 것이다
    waiting = documents_without_label(conn, LLM, "dart")
    assert [d.doc_id for d in waiting] == [documents[1].doc_id, documents[3].doc_id, documents[4].doc_id]
    assert count_documents_without_label(conn, LLM, "dart") == 3


def test_another_labelers_label_does_not_count(conn, documents):
    for document in documents:
        add_label(conn, Label(document.doc_id, RULE, "other", 1), NOW)
    assert len(documents_without_label(conn, LLM, "dart")) == 5
    assert count_documents_without_label(conn, LLM, "dart") == 5
    assert documents_without_label(conn, RULE, "dart") == []


def test_documents_without_label_stop_at_the_limit(conn, documents):
    assert [d.doc_id for d in documents_without_label(conn, LLM, "dart", limit=2)] == \
        [documents[0].doc_id, documents[1].doc_id]
    assert count_documents_without_label(conn, LLM, "dart") == 5       # 세는 쪽은 limit과 상관없다


def test_documents_without_label_keep_to_one_source(conn, documents):
    assert documents_without_label(conn, LLM, "news") == []
    assert count_documents_without_label(conn, LLM, "news") == 0


# ── 두 라벨러를 나란히 ────────────────────────────────────────────────────────

def test_labels_by_document_finds_one_labelers_labels(conn, documents):
    first, second, third = documents[:3]
    add_label(conn, Label(first.doc_id, LLM, "financing", 1, evidence="답"), NOW)
    add_label(conn, Label(second.doc_id, LLM, "parse_fail", 1), NOW)
    add_label(conn, Label(third.doc_id, RULE, "other", 1), NOW)          # 다른 라벨러의 것
    found = labels_by_document(conn, LLM, [d.doc_id for d in documents])
    assert found == {first.doc_id: Label(first.doc_id, LLM, "financing", 1, evidence="답"),
                     second.doc_id: Label(second.doc_id, LLM, "parse_fail", 1)}


def test_labels_by_document_looks_only_at_the_asked_documents(conn, documents):
    for document in documents:
        add_label(conn, Label(document.doc_id, LLM, "other", 1), NOW)
    assert list(labels_by_document(conn, LLM, [documents[1].doc_id])) == [documents[1].doc_id]
    assert labels_by_document(conn, LLM, []) == {}


def test_agreement_counts_documents_both_labelers_labeled(conn, documents):
    rule_says = ["financing", "financing", "other", "other", "other"]
    llm_says = ["financing", "legal", "other", "parse_fail"]              # 다섯째에는 LLM 라벨이 없다
    for document, category in zip(documents, rule_says):
        add_label(conn, Label(document.doc_id, RULE, category, 1), NOW)
    for document, category in zip(documents, llm_says):
        add_label(conn, Label(document.doc_id, LLM, category, 1), NOW)
    assert count_agreement(conn, LLM, RULE) == (2, 4)
    assert count_agreement(conn, RULE, LLM) == (2, 4)


def test_agreement_is_zero_of_zero_when_one_labeler_has_no_labels(conn, documents):
    add_label(conn, Label(documents[0].doc_id, RULE, "other", 1), NOW)
    assert count_agreement(conn, LLM, RULE) == (0, 0)


def test_latest_labeled_documents_carry_the_source_address(conn, documents):
    add_label(conn, label_for(documents[1], "financing", "유상증자"), NOW)
    (found,) = latest_labeled_documents(conn, RULE, "dart", 10)
    assert found.document.source_url == "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260102000002"


# ── 문서와 라벨을 함께 읽기 ───────────────────────────────────────────────────

def test_documents_with_label_gives_every_document_and_none_where_there_is_no_label(conn, documents):
    labeled = label_for(documents[0], "financing", "유상증자")
    add_label(conn, labeled, NOW)
    found = documents_with_label(conn, RULE, "dart")
    assert len(found) == len(documents)
    assert dict((document.doc_id, label) for document, label in found) == {
        documents[0].doc_id: labeled, documents[1].doc_id: None, documents[2].doc_id: None,
        documents[3].doc_id: None, documents[4].doc_id: None}


def test_documents_with_label_takes_only_that_labelers_label(conn, documents):
    add_label(conn, label_for(documents[0], "financing", "유상증자"), NOW)
    add_label(conn, label_for(documents[0], "other", labeler=LLM), NOW)
    add_label(conn, label_for(documents[1], "contract", labeler=LLM), NOW)
    by_rule = dict((document.doc_id, label) for document, label in documents_with_label(conn, RULE, "dart"))
    by_llm = dict((document.doc_id, label) for document, label in documents_with_label(conn, LLM, "dart"))
    assert by_rule[documents[0].doc_id].category == "financing" and by_rule[documents[1].doc_id] is None
    assert by_llm[documents[0].doc_id].category == "other" and by_llm[documents[1].doc_id].category == "contract"
    assert len(by_rule) == len(by_llm) == len(documents)       # 라벨이 여럿이어도 문서는 한 번씩만 나온다


def test_documents_with_label_takes_only_that_source(conn, documents):
    link = "https://news.example.com/1"
    article = Document(news_doc_id("000001", link), "news", "000001", "가나다전자", "가나다전자 새 소식",
                       date(2026, 1, 3))
    add_document(conn, article, f"000001:{link}")
    assert [document.doc_id for document, _ in documents_with_label(conn, RULE, "news")] == [article.doc_id]
    assert article.doc_id not in [document.doc_id for document, _ in documents_with_label(conn, RULE, "dart")]


def test_documents_with_label_come_newest_first(conn):
    days = [date(2026, 1, 5), date(2026, 1, 7), date(2026, 1, 6)]
    for number, day in enumerate(days, 1):
        add_document(conn, replace(filing(number, "사업보고서"), pub_date=day), f"2026010200000{number}")
    add_document(conn, replace(filing(9, "분기보고서"), pub_date=date(2026, 1, 7)), "20260102000009")
    found = documents_with_label(conn, RULE, "dart")
    assert [(document.pub_date.day, document.doc_id[-1]) for document, _ in found] == [
        (7, "9"), (7, "2"), (6, "3"), (5, "1")]    # 같은 날이면 문서 번호가 큰 것부터


def test_documents_with_label_carry_the_source_address(conn, documents):
    found = dict((document.doc_id, document) for document, _ in documents_with_label(conn, RULE, "dart"))
    assert found[documents[1].doc_id].source_url == "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260102000002"
