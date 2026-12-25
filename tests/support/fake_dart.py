"""시험용 가짜 DART. 아래 자료는 모두 지어낸 것이고 실제 응답을 옮긴 것이 아니다.

응답의 모양(항목 이름, 상태 코드)은 DART 개발가이드 '공시검색'과 '고유번호'를 따랐다.
"""
import io
import zipfile
from datetime import date

from kmec.collect.dart import CORP_CODE_URL, LIST_URL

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


def corp_code_file(*companies: tuple[str, str, str], member: str = "CORPCODE.xml") -> bytes:
    """DART가 주는 모양의 회사 고유번호 파일(압축 파일). companies는 (고유번호, 이름, 종목 코드)다."""
    entries = "".join(f"<list><corp_code>{code}</corp_code><corp_name>{name}</corp_name>"
                      f"<corp_eng_name>Test</corp_eng_name><stock_code>{stock or ' '}</stock_code>"
                      f"<modify_date>2026010{n % 9 + 1}</modify_date></list>"
                      for n, (code, name, stock) in enumerate(companies))
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, f'<?xml version="1.0" encoding="UTF-8"?><result>{entries}</result>')
    return packed.getvalue()


class FakeDartFile:
    """회사 고유번호 파일을 달라는 요청에 넣어 둔 것(바이트나 오류)을 차례로 돌려준다."""

    def __init__(self, *outcomes: bytes | Exception):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def __call__(self, url: str, params: dict, timeout: float, max_bytes: int | None = None) -> bytes:
        assert url == CORP_CODE_URL
        self.calls.append({**params, "max_bytes": max_bytes})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeDart:
    """(날짜, 시장)별로 넣어 둔 공시를 쪽으로 나눠 돌려준다.

    시장(corp_cls)을 적지 않은 요청에는, 넣어 둔 모든 공시 가운데 기간과 회사에 맞는 것을 접수번호 순으로 돌려준다.
    """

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
        if "corp_cls" in params:
            assert params["bgn_de"] == params["end_de"]
            day = date(int(params["bgn_de"][:4]), int(params["bgn_de"][4:6]), int(params["bgn_de"][6:]))
            found = self.filings.get((day, params["corp_cls"]), [])
        else:
            found = [filing for filings in self.filings.values() for filing in filings
                     if params["bgn_de"] <= filing["rcept_dt"] <= params["end_de"]
                     and params.get("corp_code") in (None, filing["corp_code"])]
            found.sort(key=lambda filing: filing["rcept_no"], reverse=params["sort_mth"] == "desc")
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
