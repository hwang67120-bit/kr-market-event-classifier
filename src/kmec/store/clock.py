"""시각을 다루는 한 가지 방법: DB에 적는 글자, 한국 날짜."""
from datetime import date, datetime, time, timedelta, timezone

KST = timezone(timedelta(hours=9))   # 한국 시간. 서머타임이 없어 늘 UTC보다 9시간 빠르다


def _require_timezone(moment: datetime) -> None:
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        raise ValueError("시각에는 시간대가 있어야 합니다")


def utc_stamp(moment: datetime) -> str:
    """시각을 UTC 기준 글자로 바꾼다. 시간대가 없는 시각은 받지 않는다."""
    _require_timezone(moment)
    return moment.astimezone(timezone.utc).isoformat()


def kst_day(moment: datetime) -> date:
    """그 시각의 한국 날짜."""
    _require_timezone(moment)
    return moment.astimezone(KST).date()


def kst_day_start(moment: datetime) -> datetime:
    """그 시각이 속한 한국 날짜가 시작한 때(0시)."""
    return datetime.combine(kst_day(moment), time.min, tzinfo=KST)
