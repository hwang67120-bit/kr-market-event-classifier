from datetime import date, datetime, timedelta, timezone

import pytest

from kmec.store.raw_files import (
    CorruptRawFile,
    InvalidRawRecord,
    append_raw,
    content_hash,
    iter_raw,
    raw_days,
    raw_file,
)

# 아래 값은 모두 시험용으로 지어낸 것이다.
DAY = date(2026, 1, 2)
T1 = datetime(2026, 1, 3, 1, 0, tzinfo=timezone.utc)
T2 = T1 + timedelta(hours=5)
A = ("20260102000001", {"corp_name": "가나다전자", "report_nm": "단일판매ㆍ공급계약체결"})
B = ("20260102000002", {"corp_name": "라마바화학", "report_nm": "주요사항보고서"})


def test_file_layout(tmp_path):
    assert raw_file(tmp_path, "dart", DAY) == tmp_path / "dart" / "2026-01-02.jsonl"


def test_append_then_read_back(tmp_path):
    result = append_raw(tmp_path, "dart", DAY, [A, B], T1)
    assert (result.added, result.skipped) == (2, 0)
    records = list(iter_raw(tmp_path, "dart"))
    assert [(r.key, r.payload) for r in records] == [A, B]
    assert all(r.fetched_at == T1 for r in records)
    assert records[0].content_hash == content_hash(A[1])


def test_korean_text_is_stored_readably(tmp_path):
    append_raw(tmp_path, "dart", DAY, [A], T1)
    assert "가나다전자" in raw_file(tmp_path, "dart", DAY).read_text(encoding="utf-8")


def test_same_record_twice_is_stored_once(tmp_path):
    append_raw(tmp_path, "dart", DAY, [A], T1)
    before = raw_file(tmp_path, "dart", DAY).read_bytes()
    result = append_raw(tmp_path, "dart", DAY, [A], T2)
    assert (result.added, result.skipped) == (0, 1)
    assert raw_file(tmp_path, "dart", DAY).read_bytes() == before


def test_duplicates_inside_one_batch_are_stored_once(tmp_path):
    result = append_raw(tmp_path, "dart", DAY, [A, A, B], T1)
    assert (result.added, result.skipped) == (2, 1)


def test_key_order_inside_the_payload_does_not_matter(tmp_path):
    reordered = (A[0], dict(reversed(list(A[1].items()))))
    append_raw(tmp_path, "dart", DAY, [A], T1)
    assert append_raw(tmp_path, "dart", DAY, [reordered], T2).added == 0


def test_correction_is_appended_and_the_old_line_stays(tmp_path):
    append_raw(tmp_path, "dart", DAY, [A], T1)
    corrected = (A[0], {**A[1], "report_nm": "[기재정정]단일판매ㆍ공급계약체결"})
    assert append_raw(tmp_path, "dart", DAY, [corrected], T2).added == 1
    records = list(iter_raw(tmp_path, "dart", DAY))
    assert [r.payload for r in records] == [A[1], corrected[1]]
    assert [r.fetched_at for r in records] == [T1, T2]


def test_earlier_bytes_never_change(tmp_path):
    """몇 번을 덧붙여도 앞서 쓴 내용은 파일의 앞부분에 그대로 있다."""
    path = raw_file(tmp_path, "dart", DAY)
    previous = b""
    batches = [[A], [B], [A, B], [(A[0], {"report_nm": "정정"})], []]
    for index, batch in enumerate(batches):
        append_raw(tmp_path, "dart", DAY, batch, T1 + timedelta(hours=index))
        current = path.read_bytes()
        assert current.startswith(previous)
        previous = current
    assert len(list(iter_raw(tmp_path, "dart"))) == 3


def test_nothing_new_creates_no_file(tmp_path):
    append_raw(tmp_path, "dart", DAY, [], T1)
    assert not raw_file(tmp_path, "dart", DAY).exists()


def test_days_are_separate_files_and_read_in_date_order(tmp_path):
    later = DAY + timedelta(days=1)
    append_raw(tmp_path, "dart", later, [B], T1)
    append_raw(tmp_path, "dart", DAY, [A], T1)
    assert raw_days(tmp_path, "dart") == [DAY, later]
    assert [r.key for r in iter_raw(tmp_path, "dart")] == [A[0], B[0]]
    assert [r.key for r in iter_raw(tmp_path, "dart", later)] == [B[0]]


def test_sources_are_kept_apart(tmp_path):
    append_raw(tmp_path, "dart", DAY, [A], T1)
    assert list(iter_raw(tmp_path, "news")) == []
    assert raw_days(tmp_path, "news") == []


@pytest.mark.parametrize("records", [
    [("", {"a": 1})],                    # 빈 키
    [(None, {"a": 1})],
    [("k", ["목록"])],                    # 묶음이 아닌 내용
    [("k", {"a": {1, 2}})],              # JSON으로 적을 수 없는 값
    [("k", {"a": float("nan")})],
])
def test_a_bad_record_stops_the_whole_batch(tmp_path, records):
    """하나라도 틀리면 그 묶음에서는 아무것도 쓰지 않는다."""
    append_raw(tmp_path, "dart", DAY, [A], T1)
    before = raw_file(tmp_path, "dart", DAY).read_bytes()
    with pytest.raises(InvalidRawRecord):
        append_raw(tmp_path, "dart", DAY, [B] + records, T2)
    assert raw_file(tmp_path, "dart", DAY).read_bytes() == before


@pytest.mark.parametrize("source", ["", "DART", "da rt", "../x", "공시"])
def test_source_name_is_restricted(tmp_path, source):
    with pytest.raises(InvalidRawRecord):
        append_raw(tmp_path, source, DAY, [A], T1)


def test_time_without_zone_is_rejected(tmp_path):
    with pytest.raises(InvalidRawRecord):
        append_raw(tmp_path, "dart", DAY, [A], datetime(2026, 1, 3, 1, 0))


def test_date_must_be_a_date(tmp_path):
    with pytest.raises(InvalidRawRecord):
        append_raw(tmp_path, "dart", "2026-01-02", [A], T1)
    with pytest.raises(InvalidRawRecord):
        append_raw(tmp_path, "dart", T1, [A], T1)


@pytest.mark.parametrize("damage", [
    b'{"key": "k", "fetched_at"',        # 쓰다가 끊긴 마지막 줄
    b"not json\n",                       # JSON이 아닌 줄
    b'{"key": "k"}\n',                   # 항목이 빠진 줄
])
def test_a_damaged_file_is_neither_read_nor_written(tmp_path, damage):
    append_raw(tmp_path, "dart", DAY, [A], T1)
    path = raw_file(tmp_path, "dart", DAY)
    with open(path, "ab") as handle:
        handle.write(damage)
    damaged = path.read_bytes()
    with pytest.raises(CorruptRawFile):
        list(iter_raw(tmp_path, "dart"))
    with pytest.raises(CorruptRawFile):
        append_raw(tmp_path, "dart", DAY, [B], T2)
    assert path.read_bytes() == damaged


def test_a_complete_last_line_without_a_newline_is_also_damage(tmp_path):
    """줄 내용은 온전한데 줄바꿈만 빠진 경우. 그대로 덧붙이면 다음 건이 같은 줄에 붙어 버린다."""
    append_raw(tmp_path, "dart", DAY, [A], T1)
    path = raw_file(tmp_path, "dart", DAY)
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    damaged = path.read_bytes()
    with pytest.raises(CorruptRawFile):
        list(iter_raw(tmp_path, "dart"))
    with pytest.raises(CorruptRawFile):
        append_raw(tmp_path, "dart", DAY, [B], T2)
    assert path.read_bytes() == damaged
