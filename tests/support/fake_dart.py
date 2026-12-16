"""시험용 가짜 DART. 아래 자료는 모두 지어낸 것이고 실제 응답을 옮긴 것이 아니다.

응답의 모양(항목 이름, 상태 코드)은 DART 개발가이드 '공시검색'을 따랐다.
"""
from datetime import date

from kmec.collect.dart import LIST_URL

API_KEY = "0123456789abcdef0123456789abcdef01234567"  # 40자리 가짜 키


def item(day: date, number: int, corp_cls: str = "Y", report_nm: str = "주요사항보고서") -> dict:
    return {
        "corp_cls": corp_cls,
        "corp_name": f"시험회사{number}",
        "corp_code": f"{number:08d}",
        "stock_code": f"{number:06d}",
        "report_nm": report_nm,
        "rcept_no": f"{day:%Y%m%d}{number:06d}",
        "flr_nm": f"시험회사{number}",
        "rcept_dt": f"{day:%Y%m%d}",
        "rm": "",
    }


class FakeDart:
    """(날짜, 시장)별로 넣어 둔 공시를 쪽으로 나눠 돌려준다."""

    def __init__(self, filings: dict[tuple[date, str], list[dict]] | None = None):
        self.filings = filings or {}
        self.calls: list[dict] = []
        self.scripted: list[dict | Exception] = []  # 먼저 내보낼 응답이나 오류

    def __call__(self, url: str, params: dict, timeout: float) -> dict:
        assert url == LIST_URL
        self.calls.append(dict(params))
        if self.scripted:
            outcome = self.scripted.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        assert params["bgn_de"] == params["end_de"]
        day = date(int(params["bgn_de"][:4]), int(params["bgn_de"][4:6]), int(params["bgn_de"][6:]))
        found = self.filings.get((day, params["corp_cls"]), [])
        if not found:
            return {"status": "013", "message": "조회된 데이타가 없습니다."}
        size, page = int(params["page_count"]), int(params["page_no"])
        total_page = -(-len(found) // size)
        return {
            "status": "000", "message": "정상",
            "page_no": page, "page_count": size,
            "total_count": len(found), "total_page": total_page,
            "list": found[(page - 1) * size: page * size],
        }
