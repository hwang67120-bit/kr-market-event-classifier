"""실행 화면: 말로 묻는 화면 한 장과, 그 화면이 부르는 주소.

    scripts/ui.bat            # 이 컴퓨터에서만 열림: http://127.0.0.1:8000  (리눅스: bash scripts/ui.sh)
    scripts/ui.bat --lan      # 집 안의 다른 컴퓨터에서도 열림

말을 적으면 공시·뉴스 도우미(kmec.pipelines.helper)가 도구를 골라 찾아 주고, 한 일과 결과를 보여 준다.
화면은 자료를 바꾸지 않는다. 저장된 자료는 읽기만 하고, 새로 받은 뉴스와 공시는 저장하지 않는다.
자료를 바꾸는 일(수집, 정제, 라벨)은 명령으로 한다 (README 의 "실행", docs/commands.md).
한 번에 말 하나만 답한다. 앞의 말에 답하기 전에 온 말은 거절한다.
"""
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from kmec.collect.news import NewsSource
from kmec.domain.explanations import load_explanations
from kmec.domain.settings import MissingSecret, Settings, secret
from kmec.pipelines import helper as helper_pipeline
from kmec.pipelines.collect import DART_KEY_NAME, NAVER_ID_NAME, NAVER_SECRET_NAME, make_news_client
from kmec.pipelines.fresh_filings import FreshFilings
from kmec.serve.helper_view import answer_for_page

HELPER_PAGE_FILE = Path(__file__).parent / "static" / "helper.html"
# 화면에서 고르는 "찾는 곳"
FRESH = "fresh"     # 뉴스는 네이버에서, 공시는 DART에서 새로 받아 찾는다 (저장하지 않음)
STORED = "stored"   # 저장된 실제 자료에서만 찾는다
DEMO = "demo"       # 견본 자료(지어낸 공시)에서 찾는다
WHERE_TO_LOOK = (FRESH, STORED, DEMO)


class HelperOrder(BaseModel):
    """화면이 보내는 요청."""
    message: str
    where: str = STORED    # 찾는 곳: WHERE_TO_LOOK 가운데 하나


def _require_json(request: Request) -> None:
    """JSON으로 온 요청만 받는다.

    브라우저는 JSON 요청을 다른 사이트로 보내기 전에 먼저 허락을 묻는데, 이 화면은 허락하지 않는다.
    그래서 다른 사이트의 화면이 이 주소를 몰래 눌러 실행시키지 못한다.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(status_code=415, detail="JSON 요청만 받습니다")


def _has_secrets(settings: Settings, *names: str) -> bool:
    """그 이름의 인증 정보가 모두 있는가. 값은 돌려주지 않는다."""
    try:
        for name in names:
            secret(name, env_file=settings.env_file)
    except MissingSecret:
        return False
    return True


def _fresh_news_source(app: FastAPI, settings: Settings) -> NewsSource:
    """뉴스를 새로 받아 찾을 곳. 처음 쓸 때 한 번 만들어, 프로그램이 떠 있는 동안 요청 수 상한을 함께 센다."""
    if app.state.fresh_news is None:
        app.state.fresh_news = make_news_client(settings, settings.helper.max_news_requests)
    return app.state.fresh_news


def _fresh_filings(app: FastAPI, settings: Settings) -> tuple[FreshFilings | None, str]:
    """공시를 새로 받아 찾을 곳. 열 수 없으면 None과 그 까닭. 열리면 프로그램이 떠 있는 동안 함께 쓴다."""
    if app.state.fresh_filings is None:
        app.state.fresh_filings, reason = helper_pipeline.fresh_filings_or_reason(settings)
        return app.state.fresh_filings, reason
    return app.state.fresh_filings, ""


def _requests_made(app: FastAPI, settings: Settings) -> dict:
    """새로 받아 찾기에 쓴 요청 수와 상한 (이 프로그램이 떠 있는 동안)."""
    news, filings = app.state.fresh_news, app.state.fresh_filings
    return {"news_requests": {"used": 0 if news is None else news.requests_made,
                              "limit": settings.helper.max_news_requests},
            "filing_requests": {"used": 0 if filings is None else filings.source.requests_made,
                                "limit": settings.helper.max_filing_requests}}


def _answer_by_helper(app: FastAPI, settings: Settings, order: HelperOrder) -> dict:
    if order.where not in WHERE_TO_LOOK:
        raise ValueError(f"찾는 곳은 {list(WHERE_TO_LOOK)} 가운데 하나여야 합니다: {order.where!r}")
    fresh_news, fresh_filings, no_filings_reason = None, None, ""
    if order.where == FRESH:
        fresh_news = _fresh_news_source(app, settings)
        fresh_filings, no_filings_reason = _fresh_filings(app, settings)
    is_demo = order.where == DEMO
    dataset_name = helper_pipeline.DEMO_DATA if is_demo else helper_pipeline.REAL_DATA
    helper = helper_pipeline.open_helper(settings.for_demo() if is_demo else settings, fresh_news=fresh_news,
                                         fresh_filings=fresh_filings, no_fresh_filings_reason=no_filings_reason,
                                         dataset_name=dataset_name)
    answer = helper.answer(order.message, helper_pipeline.today_in_korea())   # 말은 도우미가 다듬고 검사한다
    return {**answer_for_page(answer, load_explanations(settings.explanations_file, helper.categories)),
            "model": settings.llm.model, "where": order.where, **_requests_made(app, settings)}


@contextmanager
def _one_at_a_time(busy: threading.Lock) -> Iterator[None]:
    if not busy.acquire(blocking=False):
        raise HTTPException(status_code=409,
                            detail="앞의 말에 아직 답하는 중입니다. 답이 나온 뒤에 다시 보내 주세요.")
    try:
        yield
    finally:
        busy.release()


def create_app(settings: Settings, *, fresh_news: NewsSource | None = None,
               fresh_filings: FreshFilings | None = None) -> FastAPI:
    """실행 화면의 앱을 만든다.

    fresh_news와 fresh_filings는 새로 받아 찾을 곳이다 (시험에서는 가짜를 넣는다).
    주지 않으면 처음 쓸 때 인증 정보와 받아 둔 회사 고유번호 파일로 만든다.
    """
    app = FastAPI(title="주식 공시·뉴스 도우미", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.busy = threading.Lock()
    app.state.fresh_news = fresh_news
    app.state.fresh_filings = fresh_filings

    @app.get("/", response_class=HTMLResponse)
    def helper_page() -> str:
        return HELPER_PAGE_FILE.read_text(encoding="utf-8")

    @app.get("/api/helper")
    def helper_status() -> dict:
        """화면이 처음에 읽는 것: 모델 이름, 새로 받을 수 있는지, 쓴 요청 수. 인증 정보의 값은 주지 않는다."""
        return {"model": settings.llm.model,
                "can_fetch_fresh_news": _has_secrets(settings, NAVER_ID_NAME, NAVER_SECRET_NAME),
                "can_fetch_fresh_filings": (_has_secrets(settings, DART_KEY_NAME)
                                            and settings.corp_codes_file.is_file()),
                "max_message_chars": helper_pipeline.MAX_MESSAGE_CHARS, **_requests_made(app, settings)}

    @app.post("/api/helper", dependencies=[Depends(_require_json)])
    def helper_route(order: HelperOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                return _answer_by_helper(app, settings, order)
            except (ValueError, MissingSecret) as error:   # 말이 없거나 너무 김, 모르는 찾는 곳, 인증 정보 없음
                raise HTTPException(status_code=400, detail=str(error)) from error

    return app
