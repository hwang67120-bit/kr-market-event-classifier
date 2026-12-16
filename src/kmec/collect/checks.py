"""자료 검사 (docs/plan.md 15번의 2층).

- 원본을 센다: 줄 수, 서로 다른 키, 날짜 범위, 날짜별 건수, 빈 칸.
- 원본 건수 = 문서 건수 + 뺀 건수 인지 확인한다. 다르면 오류를 낸다.
"""
import sqlite3
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from kmec.store.db import (
    count_documents,
    count_excluded,
    document_raw_keys,
    excluded_by_reason,
    excluded_raw_keys,
)
from kmec.store.raw_files import iter_raw, raw_days


class CountMismatch(RuntimeError):
    """원본 건수와 (문서 + 뺀 것) 건수가 맞지 않는다."""


def raw_summary(raw_dir: Path, source: str, blank_fields: Sequence[str] = ()) -> dict:
    """원본 파일을 세어 요약한다. blank_fields는 빈 칸을 셀 항목 이름들이다."""
    days = raw_days(raw_dir, source)
    keys: set[str] = set()
    records = 0
    per_day: dict[str, int] = {}
    blank: Counter = Counter({name: 0 for name in blank_fields})
    for day in days:
        day_keys: set[str] = set()
        for record in iter_raw(raw_dir, source, day):
            records += 1
            if record.key in keys:
                continue  # 같은 키가 다시 온 줄은 건수와 빈 칸에 두 번 세지 않는다
            keys.add(record.key)
            day_keys.add(record.key)
            for name in blank_fields:
                value = record.payload.get(name)
                if not isinstance(value, str) or not value.strip():
                    blank[name] += 1
        per_day[day.isoformat()] = len(day_keys)
    return {
        "records": records,
        "keys": len(keys),
        "later_versions": records - len(keys),
        "days": len(days),
        "first_day": days[0].isoformat() if days else None,
        "last_day": days[-1].isoformat() if days else None,
        "per_day": per_day,
        "blank": dict(blank),
    }


def _raw_keys(raw_dir: Path, source: str) -> set[str]:
    return {record.key for record in iter_raw(raw_dir, source)}


def verify_counts(conn: sqlite3.Connection, raw_dir: Path, source: str) -> dict:
    """원본의 키마다 문서이거나 뺀 목록에 정확히 한 번 있는지 확인한다.

    건수만 비교하지 않고 키 자체를 맞춰 본다. 하나가 빠지고 엉뚱한 하나가 들어가도
    건수는 같아지기 때문이다.
    """
    raw = _raw_keys(raw_dir, source)
    documents = document_raw_keys(conn, source)
    excluded = excluded_raw_keys(conn, source)
    report = {
        "raw_keys": len(raw),
        "documents": count_documents(conn, source),
        "excluded": count_excluded(conn, source),
        "excluded_by_reason": excluded_by_reason(conn, source),
    }
    problems = []
    missing = raw - documents - excluded
    if missing:
        problems.append(f"원본에는 있는데 문서에도 뺀 목록에도 없는 것 {len(missing)}건 "
                        f"(예: {sorted(missing)[:3]})")
    unknown = (documents | excluded) - raw
    if unknown:
        problems.append(f"원본에 없는데 DB에 있는 것 {len(unknown)}건 (예: {sorted(unknown)[:3]})")
    both = documents & excluded
    if both:
        problems.append(f"문서와 뺀 목록 양쪽에 있는 것 {len(both)}건 (예: {sorted(both)[:3]})")
    # 위 세 검사를 모두 통과하면 아래 합도 맞는다 (표가 같은 키를 두 번 받지 않으므로).
    # 표의 제약이 바뀌었을 때를 위한 안전망으로 남겨 둔다.
    if report["raw_keys"] != report["documents"] + report["excluded"]:
        problems.append(f"원본 {report['raw_keys']}건 ≠ 문서 {report['documents']}건 "
                        f"+ 뺀 것 {report['excluded']}건")
    if problems:
        raise CountMismatch(f"{source}: " + " / ".join(problems))
    return report
