"""받은 원본을 파일에 덧붙인다 (docs/design.md 4번).

    <raw_dir>/<출처>/<날짜>.jsonl      한 줄에 한 건

지키는 것:
- 덧붙이기만 한다. 이미 쓴 줄은 바꾸지도 지우지도 않는다.
- 같은 키에 같은 내용이 다시 오면 쓰지 않는다.
- 같은 키에 다른 내용이 오면(정정) 받은 시각을 붙여 새 줄로 덧붙인다. 앞 줄은 그대로 둔다.
- 파일이 깨져 있으면 읽지도 쓰지도 않고 멈춘다.

한 번에 한 프로그램만 쓴다고 가정한다. 여러 프로그램이 같은 파일에 동시에 쓰는 경우는 막지 않는다.
"""
import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

_SOURCE = re.compile(r"[a-z][a-z0-9_]*")


class InvalidRawRecord(ValueError):
    """원본으로 저장할 수 없는 값."""


class CorruptRawFile(RuntimeError):
    """원본 파일이 깨져 있다."""


@dataclass(frozen=True, slots=True)
class RawRecord:
    key: str
    fetched_at: datetime
    content_hash: str
    payload: dict


@dataclass(frozen=True, slots=True)
class AppendResult:
    added: int
    skipped: int  # 이미 같은 내용이 있어서 쓰지 않은 건수


def content_hash(payload: dict) -> str:
    """내용이 같으면 항목 순서가 달라도 같은 값."""
    try:
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise InvalidRawRecord(f"JSON으로 적을 수 없는 내용입니다: {error}") from None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def raw_file(raw_dir: Path, source: str, day: date) -> Path:
    if not isinstance(source, str) or not _SOURCE.fullmatch(source):
        raise InvalidRawRecord(f"출처 이름은 영문 소문자·숫자·밑줄만 씁니다: {source!r}")
    if not isinstance(day, date) or isinstance(day, datetime):
        raise InvalidRawRecord(f"날짜여야 합니다: {day!r}")
    return Path(raw_dir) / source / f"{day.isoformat()}.jsonl"


def _read_file(path: Path) -> list[RawRecord]:
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise CorruptRawFile(f"마지막 줄이 끝나지 않았습니다 (쓰다가 끊긴 것으로 보임): {path}")
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        try:
            item = json.loads(line)
            records.append(RawRecord(
                key=item["key"],
                fetched_at=datetime.fromisoformat(item["fetched_at"]),
                content_hash=item["content_hash"],
                payload=item["payload"],
            ))
        except (ValueError, KeyError, TypeError) as error:
            raise CorruptRawFile(f"{path} {number}번째 줄을 읽을 수 없습니다: {error!r}") from None
    return records


def append_raw(raw_dir: Path, source: str, day: date,
               records: Iterable[tuple[str, dict]], fetched_at: datetime) -> AppendResult:
    """(키, 내용) 묶음을 그날의 파일에 덧붙인다."""
    path = raw_file(raw_dir, source, day)
    if not isinstance(fetched_at, datetime) or fetched_at.tzinfo is None:
        raise InvalidRawRecord("fetched_at에는 시간대가 있어야 합니다")
    stamp = fetched_at.astimezone(timezone.utc).isoformat()

    seen = {(r.key, r.content_hash) for r in _read_file(path)} if path.exists() else set()
    lines = []
    skipped = 0
    for key, payload in records:
        if not isinstance(key, str) or not key.strip():
            raise InvalidRawRecord(f"키가 비어 있습니다: {key!r}")
        if not isinstance(payload, dict):
            raise InvalidRawRecord(f"내용은 이름과 값의 묶음이어야 합니다 (키 {key})")
        digest = content_hash(payload)
        if (key, digest) in seen:
            skipped += 1
            continue
        seen.add((key, digest))
        lines.append(json.dumps(
            {"key": key, "fetched_at": stamp, "content_hash": digest, "payload": payload},
            ensure_ascii=False, allow_nan=False,
        ))

    # 위에서 하나라도 틀리면 여기까지 오지 않으므로, 파일에는 전부 쓰이거나 하나도 안 쓰인다.
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as handle:
            handle.write(("\n".join(lines) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
    return AppendResult(added=len(lines), skipped=skipped)


def raw_days(raw_dir: Path, source: str) -> list[date]:
    """그 출처에 파일이 있는 날짜들, 오래된 순."""
    folder = raw_file(raw_dir, source, date.min).parent
    if not folder.is_dir():
        return []
    return sorted(date.fromisoformat(p.stem) for p in folder.glob("*.jsonl"))


def iter_raw(raw_dir: Path, source: str, day: date | None = None) -> Iterator[RawRecord]:
    """저장된 원본을 날짜순, 쓴 순서대로 돌려준다. day를 주면 그날 것만."""
    days = [day] if day is not None else raw_days(raw_dir, source)
    for one_day in days:
        path = raw_file(raw_dir, source, one_day)
        if path.exists():
            yield from _read_file(path)
