"""DB에 시각을 적는 한 가지 방법."""
from datetime import datetime, timezone


def utc_stamp(moment: datetime) -> str:
    """시각을 UTC 기준 글자로 바꾼다. 시간대가 없는 시각은 받지 않는다."""
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        raise ValueError("시각에는 시간대가 있어야 합니다")
    return moment.astimezone(timezone.utc).isoformat()
