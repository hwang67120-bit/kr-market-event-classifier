import sqlite3
from datetime import date, datetime, time, timezone

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.themes import CONFIRMED, REJECTED, UNREAD_BUCKET, UNREAD_VERDICT, ThemeConfirmation, ThemeLabel
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, add_document, connect
from kmec.store.runs import start_run
from kmec.store.theme_confirmations import (
    add_theme_confirmation,
    count_confirmed_in_bucket,
    count_documents_to_confirm,
    count_settled_documents,
    count_verdicts_by_bucket,
    documents_to_confirm,
    documents_with_verdict,
    get_theme_confirmation,
    latest_confirmed_in_bucket,
)
from kmec.store.theme_labels import add_theme_label, get_theme_label

# 아래 값은 모두 시험용으로 지어낸 것이다.
NOW = datetime(2026, 1, 6, 9, 0, tzinfo=timezone.utc)
GROUP, LABELER, CONFIRMER = "aaaaaaaaaaaa", "llm:fake-model-1b:p1", "llm:fake-confirmer-1b:p1"
OTHER_GROUP, OTHER_LABELER, OTHER_CONFIRMER = "bbbbbbbbbbbb", "llm:fake-model-1b:p2", "llm:fake-confirmer-1b:p2"
OF_KIND = (GROUP, LABELER, CONFIRMER, "news")


def news(number: int, day: int = 2, at: time | None = None, stock_code: str = "000001") -> Document:
    return Document(news_doc_id(stock_code, f"https://news.example.invalid/{number}"), "news", stock_code,
                    f"회사{stock_code}", f"제목 {number}", date(2026, 1, day), at)


FILING = Document("dart:20260102000001", "dart", "000001", "가나다전자", "공급계약 체결", date(2026, 1, 2))


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


def labeled(conn, document: Document, bucket: str, theme_group: str = GROUP, labeler: str = LABELER) -> Document:
    """문서를 넣고(이미 있으면 그대로) 테마 라벨을 붙인다."""
    add_document(conn, document, raw_key=document.doc_id)
    add_theme_label(conn, ThemeLabel(document.doc_id, theme_group, labeler, bucket), NOW)
    return document


def confirm(conn, document: Document, verdict: str, theme_group: str = GROUP, labeler: str = LABELER,
            confirmer: str = CONFIRMER) -> bool:
    confirmation = ThemeConfirmation(document.doc_id, theme_group, labeler, confirmer, verdict)
    return add_theme_confirmation(conn, confirmation, NOW)


# ── 넣기 ──────────────────────────────────────────────────────────────────────

def test_a_theme_confirmation_round_trips_with_its_run_and_time(conn):
    document = labeled(conn, news(1), "햇빛")
    run_id = start_run(conn, "confirm_theme", NOW)
    confirmation = ThemeConfirmation(document.doc_id, GROUP, LABELER, CONFIRMER, CONFIRMED)
    assert add_theme_confirmation(conn, confirmation, NOW, run_id) is True
    assert get_theme_confirmation(conn, document.doc_id, GROUP, LABELER, CONFIRMER) == confirmation
    stored = conn.execute("SELECT run_id, created_at FROM theme_confirmation").fetchone()
    assert tuple(stored) == (run_id, utc_stamp(NOW))


def test_the_same_theme_confirmation_again_adds_nothing(conn):
    document = labeled(conn, news(1), "햇빛")
    assert confirm(conn, document, REJECTED) is True
    assert confirm(conn, document, REJECTED) is False
    assert conn.execute("SELECT count(*) FROM theme_confirmation").fetchone()[0] == 1


def test_a_stored_verdict_is_never_overwritten(conn):
    document = labeled(conn, news(1), "햇빛")
    confirm(conn, document, REJECTED)
    with pytest.raises(Conflict, match="이미 다른 결과를 남겼습니다"):
        confirm(conn, document, CONFIRMED)
    assert get_theme_confirmation(conn, document.doc_id, GROUP, LABELER, CONFIRMER).verdict == REJECTED


def test_another_confirmer_keeps_its_own_verdict_on_the_same_label(conn):
    document = labeled(conn, news(1), "햇빛")
    confirm(conn, document, REJECTED)
    confirm(conn, document, CONFIRMED, confirmer=OTHER_CONFIRMER)
    assert get_theme_confirmation(conn, document.doc_id, GROUP, LABELER, CONFIRMER).verdict == REJECTED
    assert get_theme_confirmation(conn, document.doc_id, GROUP, LABELER, OTHER_CONFIRMER).verdict == CONFIRMED


def test_a_theme_confirmation_needs_a_stored_theme_label(conn):
    add_document(conn, news(1), raw_key=news(1).doc_id)             # 문서는 있지만 테마 라벨이 없다
    with pytest.raises(ValueError, match="테마 확인을 넣을 수 없습니다"):
        confirm(conn, news(1), CONFIRMED)


def test_the_table_takes_only_the_three_verdicts(conn):
    document = labeled(conn, news(1), "햇빛")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO theme_confirmation VALUES (?, ?, ?, ?, 'maybe', NULL, ?)",
                     (document.doc_id, GROUP, LABELER, CONFIRMER, utc_stamp(NOW)))


def test_a_missing_theme_confirmation_is_none(conn):
    assert get_theme_confirmation(conn, news(1).doc_id, GROUP, LABELER, CONFIRMER) is None


def test_confirming_leaves_the_theme_label_as_it_was(conn):
    document = labeled(conn, news(1), "햇빛")
    confirm(conn, document, REJECTED)
    assert get_theme_label(conn, document.doc_id, GROUP, LABELER).bucket == "햇빛"     # 걸러져도 칸은 그대로 남는다


# ── 아직 확인받지 않은 문서 ───────────────────────────────────────────────────

def test_only_documents_in_theme_buckets_wait_for_confirmation_oldest_first(conn):
    later_sun = labeled(conn, news(1, day=4), "햇빛")
    wind = labeled(conn, news(2, day=3), "바람")
    labeled(conn, news(3, day=2), "관계없음")                       # 테마 칸이 아니다
    labeled(conn, news(4, day=2), UNREAD_BUCKET)                    # 답을 읽지 못한 것도 묻지 않는다
    labeled(conn, FILING, "햇빛")                                   # 공시는 뉴스가 아니다
    assert documents_to_confirm(conn, *OF_KIND) == [(wind, "바람"), (later_sun, "햇빛")]
    assert documents_to_confirm(conn, *OF_KIND, limit=1) == [(wind, "바람")]
    assert count_documents_to_confirm(conn, *OF_KIND) == 2


def test_a_confirmed_document_no_longer_waits_whatever_the_verdict(conn):
    documents = [labeled(conn, news(number), "햇빛") for number in (1, 2, 3, 4)]
    for document, verdict in zip(documents, (CONFIRMED, REJECTED, UNREAD_VERDICT)):
        confirm(conn, document, verdict)
    assert documents_to_confirm(conn, *OF_KIND) == [(documents[3], "햇빛")]
    assert count_documents_to_confirm(conn, *OF_KIND) == 1


def test_a_verdict_of_another_confirmer_group_or_labeler_does_not_count(conn):
    document = labeled(conn, news(1), "햇빛")
    confirm(conn, document, CONFIRMED, confirmer=OTHER_CONFIRMER)
    labeled(conn, news(1), "햇빛", theme_group=OTHER_GROUP)
    confirm(conn, document, CONFIRMED, theme_group=OTHER_GROUP)
    labeled(conn, news(1), "햇빛", labeler=OTHER_LABELER)
    confirm(conn, document, CONFIRMED, labeler=OTHER_LABELER)
    assert documents_to_confirm(conn, *OF_KIND) == [(document, "햇빛")]
    assert count_confirmed_in_bucket(conn, *OF_KIND, "햇빛") == 0


# ── 세기 ──────────────────────────────────────────────────────────────────────

def test_verdicts_are_counted_by_bucket(conn):
    for number, bucket, verdict in ((1, "햇빛", CONFIRMED), (2, "햇빛", REJECTED), (3, "햇빛", REJECTED),
                                    (4, "바람", UNREAD_VERDICT)):
        confirm(conn, labeled(conn, news(number), bucket), verdict)
    labeled(conn, news(5), "바람")                                  # 아직 확인받지 않은 것은 세지 않는다
    assert count_verdicts_by_bucket(conn, *OF_KIND) == {"햇빛": {CONFIRMED: 1, REJECTED: 2},
                                                        "바람": {UNREAD_VERDICT: 1}}
    assert count_verdicts_by_bucket(conn, GROUP, LABELER, OTHER_CONFIRMER, "news") == {}


def test_documents_with_a_verdict_come_newest_first_with_their_bucket(conn):
    old = labeled(conn, news(1, day=2), "햇빛")
    new = labeled(conn, news(2, day=5), "바람")
    kept = labeled(conn, news(3, day=4), "햇빛")
    for document, verdict in ((old, REJECTED), (new, REJECTED), (kept, CONFIRMED)):
        confirm(conn, document, verdict)
    assert documents_with_verdict(conn, *OF_KIND, REJECTED) == [(new, "바람"), (old, "햇빛")]
    assert documents_with_verdict(conn, *OF_KIND, UNREAD_VERDICT) == []


# ── 찾을 때: 다 나눠 둔 문서와 확인된 문서 ────────────────────────────────────

def test_a_document_is_settled_when_it_needs_no_confirmation_or_has_one(conn):
    labeled(conn, news(1), "관계없음")
    labeled(conn, news(2), UNREAD_BUCKET)
    confirm(conn, labeled(conn, news(3), "햇빛"), REJECTED)
    confirm(conn, labeled(conn, news(4), "햇빛"), UNREAD_VERDICT)
    labeled(conn, news(5), "햇빛")                                  # 테마 칸으로 갔는데 확인을 아직 받지 않았다
    add_document(conn, news(6), raw_key=news(6).doc_id)             # 테마 라벨도 없다
    assert count_settled_documents(conn, *OF_KIND) == 4


def test_only_confirmed_documents_of_that_bucket_are_found(conn):
    sun = labeled(conn, news(1), "햇빛")
    rejected_sun = labeled(conn, news(2), "햇빛")
    unread_sun = labeled(conn, news(3), "햇빛")
    wind = labeled(conn, news(4), "바람")
    labeled(conn, news(5), "햇빛")                                  # 확인을 아직 받지 않았다
    for document, verdict in ((sun, CONFIRMED), (rejected_sun, REJECTED), (unread_sun, UNREAD_VERDICT),
                              (wind, CONFIRMED)):
        confirm(conn, document, verdict)
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 10) == [sun]
    assert count_confirmed_in_bucket(conn, *OF_KIND, "햇빛") == 1
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "물", 10) == []
    assert latest_confirmed_in_bucket(conn, GROUP, LABELER, CONFIRMER, "dart", "햇빛", 10) == []


def test_confirmed_documents_come_newest_first_up_to_the_limit(conn):
    oldest = labeled(conn, news(1, day=2, at=time(9, 0)), "햇빛")
    same_day_later = labeled(conn, news(2, day=3, at=time(15, 0)), "햇빛")
    same_day_earlier = labeled(conn, news(3, day=3, at=time(8, 0)), "햇빛")
    for document in (oldest, same_day_later, same_day_earlier):
        confirm(conn, document, CONFIRMED)
    found = latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 10)
    assert found == [same_day_later, same_day_earlier, oldest]
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 2) == found[:2]


def test_settled_and_confirmed_documents_are_narrowed_to_the_named_stocks(conn):
    ours_sun = labeled(conn, news(1, day=2, stock_code="000001"), "햇빛")
    ours_other = labeled(conn, news(2, day=3, stock_code="000001"), "관계없음")
    theirs_sun = labeled(conn, news(3, day=4, stock_code="000002"), "햇빛")
    third_sun = labeled(conn, news(4, day=5, stock_code="000003"), "햇빛")
    for document in (ours_sun, theirs_sun, third_sun):
        confirm(conn, document, CONFIRMED)
    assert ours_other.stock_code == "000001"
    assert count_settled_documents(conn, *OF_KIND, ("000001",)) == 2
    assert count_settled_documents(conn, *OF_KIND, ("000002", "000003")) == 2
    assert count_settled_documents(conn, *OF_KIND, ("999999",)) == 0
    assert count_confirmed_in_bucket(conn, *OF_KIND, "햇빛", ("000001",)) == 1
    assert count_confirmed_in_bucket(conn, *OF_KIND, "햇빛", ("000001", "000003")) == 2
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 10) == [third_sun, theirs_sun, ours_sun]
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 10, ("000001", "000003")) == [third_sun, ours_sun]
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "햇빛", 1, ("000001", "000003")) == [third_sun]
    assert latest_confirmed_in_bucket(conn, *OF_KIND, "바람", 10, ("000002",)) == []
