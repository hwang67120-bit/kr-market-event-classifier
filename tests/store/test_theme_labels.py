from datetime import date, datetime, time, timezone

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.themes import ThemeLabel
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, add_document, connect
from kmec.store.runs import start_run
from kmec.store.theme_labels import (
    add_theme_label,
    count_documents_without_theme_label,
    count_theme_labels_by_bucket,
    documents_without_theme_label,
    get_theme_label,
    latest_documents_in_bucket,
)

# 아래 값은 모두 시험용으로 지어낸 것이다.
NOW = datetime(2026, 1, 6, 9, 0, tzinfo=timezone.utc)
GROUP, LABELER = "aaaaaaaaaaaa", "llm:fake-model-1b:p1"
OTHER_GROUP, OTHER_LABELER = "bbbbbbbbbbbb", "llm:fake-model-1b:p2"


def news(number: int, day: int = 2, at: time | None = None) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001",
                    "가나다전자", f"제목 {number}", date(2026, 1, day), at)


FILING = Document("dart:20260102000001", "dart", "000001", "가나다전자", "공급계약 체결", date(2026, 1, 2))


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


def store(conn, *documents: Document) -> None:
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)


def put(conn, document: Document, bucket: str, theme_group: str = GROUP, labeler: str = LABELER) -> bool:
    return add_theme_label(conn, ThemeLabel(document.doc_id, theme_group, labeler, bucket), NOW)


# ── 넣기 ──────────────────────────────────────────────────────────────────────

def test_a_theme_label_round_trips_with_its_run_and_time(conn):
    store(conn, news(1))
    run_id = start_run(conn, "label_theme", NOW)
    label = ThemeLabel(news(1).doc_id, GROUP, LABELER, "햇빛")
    assert add_theme_label(conn, label, NOW, run_id) is True
    assert get_theme_label(conn, news(1).doc_id, GROUP, LABELER) == label
    assert tuple(conn.execute("SELECT run_id, created_at FROM theme_label").fetchone()) == (run_id, utc_stamp(NOW))


def test_the_same_theme_label_again_adds_nothing(conn):
    store(conn, news(1))
    assert put(conn, news(1), "햇빛") is True
    assert put(conn, news(1), "햇빛") is False
    assert conn.execute("SELECT count(*) FROM theme_label").fetchone()[0] == 1


def test_a_stored_bucket_is_never_overwritten(conn):
    store(conn, news(1))
    put(conn, news(1), "햇빛")
    with pytest.raises(Conflict, match="있던 것: 햇빛, 넣으려는 것: 바람"):
        put(conn, news(1), "바람")
    assert get_theme_label(conn, news(1).doc_id, GROUP, LABELER).bucket == "햇빛"


def test_another_group_or_labeler_keeps_its_own_label_on_the_same_document(conn):
    store(conn, news(1))
    put(conn, news(1), "햇빛")
    assert put(conn, news(1), "바람", theme_group=OTHER_GROUP) is True
    assert put(conn, news(1), "관계없음", labeler=OTHER_LABELER) is True
    assert get_theme_label(conn, news(1).doc_id, GROUP, LABELER).bucket == "햇빛"
    assert get_theme_label(conn, news(1).doc_id, OTHER_GROUP, LABELER).bucket == "바람"
    assert get_theme_label(conn, news(1).doc_id, GROUP, OTHER_LABELER).bucket == "관계없음"


def test_a_theme_label_needs_a_stored_document(conn):
    with pytest.raises(ValueError, match="테마 라벨을 넣을 수 없습니다"):
        put(conn, news(1), "햇빛")


def test_a_missing_theme_label_is_none(conn):
    store(conn, news(1))
    assert get_theme_label(conn, news(1).doc_id, GROUP, LABELER) is None


# ── 아직 붙이지 않은 문서 ─────────────────────────────────────────────────────

def test_documents_without_a_theme_label_come_oldest_first(conn):
    late, early, labeled = news(1, day=5), news(2, day=3), news(3, day=4)
    store(conn, late, early, labeled, FILING)
    put(conn, labeled, "햇빛")
    assert documents_without_theme_label(conn, GROUP, LABELER, "news") == [early, late]
    assert documents_without_theme_label(conn, GROUP, LABELER, "news", limit=1) == [early]
    assert count_documents_without_theme_label(conn, GROUP, LABELER, "news") == 2
    assert documents_without_theme_label(conn, GROUP, LABELER, "dart") == [FILING]


def test_a_label_of_another_group_or_labeler_does_not_count_as_labeled(conn):
    store(conn, news(1))
    put(conn, news(1), "햇빛", theme_group=OTHER_GROUP)
    put(conn, news(1), "햇빛", labeler=OTHER_LABELER)
    assert documents_without_theme_label(conn, GROUP, LABELER, "news") == [news(1)]
    assert count_documents_without_theme_label(conn, GROUP, LABELER, "news") == 1


# ── 세기 ──────────────────────────────────────────────────────────────────────

def test_buckets_are_counted_for_one_group_labeler_and_source(conn):
    store(conn, news(1), news(2), news(3), FILING)
    put(conn, news(1), "햇빛")
    put(conn, news(2), "햇빛")
    put(conn, news(3), "관계없음")
    put(conn, FILING, "햇빛")                                  # 공시에 붙은 것은 뉴스로 세지 않는다
    put(conn, news(3), "햇빛", theme_group=OTHER_GROUP)        # 다른 묶음의 것도 세지 않는다
    put(conn, news(3), "햇빛", labeler=OTHER_LABELER)
    assert count_theme_labels_by_bucket(conn, GROUP, LABELER, "news") == {"관계없음": 1, "햇빛": 2}
    assert count_theme_labels_by_bucket(conn, GROUP, LABELER, "dart") == {"햇빛": 1}
    assert count_theme_labels_by_bucket(conn, "cccccccccccc", LABELER, "news") == {}


# ── 칸으로 찾기 ───────────────────────────────────────────────────────────────

def test_documents_in_a_bucket_come_newest_first_up_to_the_limit(conn):
    oldest = news(1, day=2, at=time(9, 0))
    same_day_later = news(2, day=3, at=time(15, 0))
    same_day_earlier = news(3, day=3, at=time(8, 0))
    store(conn, oldest, same_day_later, same_day_earlier)
    for document in (oldest, same_day_later, same_day_earlier):
        put(conn, document, "햇빛")
    found = latest_documents_in_bucket(conn, GROUP, LABELER, "news", "햇빛", 10)
    assert found == [same_day_later, same_day_earlier, oldest]
    assert latest_documents_in_bucket(conn, GROUP, LABELER, "news", "햇빛", 2) == found[:2]


def test_only_that_bucket_group_labeler_and_source_are_found(conn):
    sun, wind, elsewhere = news(1), news(2), news(3)
    store(conn, sun, wind, elsewhere, FILING)
    put(conn, sun, "햇빛")
    put(conn, wind, "바람")
    put(conn, FILING, "햇빛")
    put(conn, elsewhere, "햇빛", theme_group=OTHER_GROUP)
    put(conn, elsewhere, "햇빛", labeler=OTHER_LABELER)
    assert latest_documents_in_bucket(conn, GROUP, LABELER, "news", "햇빛", 10) == [sun]
    assert latest_documents_in_bucket(conn, GROUP, LABELER, "news", "물", 10) == []


# ── 종목으로 좁히기 ───────────────────────────────────────────────────────────

def news_of(stock_code: str, number: int, day: int = 2) -> Document:
    return Document(news_doc_id(stock_code, f"https://news.example.invalid/{number}"), "news", stock_code,
                    f"회사{stock_code}", f"제목 {number}", date(2026, 1, day))


def test_theme_labels_are_counted_and_found_for_the_named_stocks_only(conn):
    ours_sun, ours_wind = news_of("000001", 1, day=2), news_of("000001", 2, day=3)
    theirs_sun, third_sun = news_of("000002", 3, day=4), news_of("000003", 4, day=5)
    store(conn, ours_sun, ours_wind, theirs_sun, third_sun)
    for document, bucket in ((ours_sun, "햇빛"), (ours_wind, "바람"), (theirs_sun, "햇빛"), (third_sun, "햇빛")):
        put(conn, document, bucket)
    of_kind = (GROUP, LABELER, "news")
    assert count_theme_labels_by_bucket(conn, *of_kind) == {"바람": 1, "햇빛": 3}
    assert count_theme_labels_by_bucket(conn, *of_kind, ("000001",)) == {"바람": 1, "햇빛": 1}
    assert count_theme_labels_by_bucket(conn, *of_kind, ("000002", "000003")) == {"햇빛": 2}
    assert count_theme_labels_by_bucket(conn, *of_kind, ("999999",)) == {}
    assert latest_documents_in_bucket(conn, *of_kind, "햇빛", 10) == [third_sun, theirs_sun, ours_sun]
    assert latest_documents_in_bucket(conn, *of_kind, "햇빛", 10, ("000001",)) == [ours_sun]
    assert latest_documents_in_bucket(conn, *of_kind, "햇빛", 10, ("000001", "000003")) == [third_sun, ours_sun]
    assert latest_documents_in_bucket(conn, *of_kind, "햇빛", 1, ("000001", "000003")) == [third_sun]
    assert latest_documents_in_bucket(conn, *of_kind, "바람", 10, ("000002",)) == []
