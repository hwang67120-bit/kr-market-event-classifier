"""실행 화면: 웹 화면 한 장과 그 화면이 부르는 주소들.

    bash scripts/ui.sh            # 이 컴퓨터에서만 열림: http://127.0.0.1:8000
    bash scripts/ui.sh --lan      # 집 안의 다른 컴퓨터에서도 열림

화면의 단추는 정해진 일만 한다: 공시 한 바퀴의 단계 실행, LLM 라벨 붙이기, 코드 시험 실행.
한 번에 한 가지 일만 한다. 앞의 일이 끝나기 전에 누른 단추는 거절한다.
"""
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from functools import partial
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from kmec.domain.categories import load_categories
from kmec.domain.settings import Settings
from kmec.pipelines.filings_cycle import (
    COLLECT,
    DEMO,
    REAL,
    FilingsJob,
    all_done,
    plan_job,
    run_steps,
    settings_for,
)
from kmec.pipelines.label_llm import run_llm_labeling
from kmec.pipelines.label_rules import FILING_SOURCE
from kmec.serve.code_tests import CodeTestReport, run_code_tests
from kmec.serve.status import LLM_LABELS_PER_CLICK, read_status

PAGE_FILE = Path(__file__).parent / "static" / "index.html"
# 화면에서 실제 공시를 한 번에 받을 수 있는 날 수. 실수로 긴 기간을 받는 것을 막는다.
MAX_REAL_DAYS_PER_RUN = 31


class RunOrder(BaseModel):
    """화면이 보내는 실행 요청."""
    dataset: str
    steps: list[str]
    first: date | None = None
    last: date | None = None


class LlmLabelOrder(BaseModel):
    """화면이 보내는 LLM 라벨 요청."""
    dataset: str


def _require_json(request: Request) -> None:
    """JSON으로 온 요청만 받는다.

    브라우저는 JSON 요청을 다른 사이트로 보내기 전에 먼저 허락을 묻는데, 이 서버는 허락하지 않는다.
    그래서 다른 사이트의 화면이 이 주소를 몰래 눌러 실행시키지 못한다.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(status_code=415, detail="JSON 요청만 받습니다")


def _require_short_real_period(first: date | None, last: date | None) -> None:
    if first is None or last is None:
        raise ValueError("실제 공시를 받으려면 시작일과 종료일을 골라 주세요")
    if first > last:
        raise ValueError(f"시작일({first})이 종료일({last})보다 뒤입니다")
    days = (last - first).days + 1
    if days > MAX_REAL_DAYS_PER_RUN:
        raise ValueError(f"화면에서는 한 번에 {MAX_REAL_DAYS_PER_RUN}일까지만 받습니다 (고른 기간: {days}일)")


def _plan(settings: Settings, order: RunOrder) -> FilingsJob:
    if order.dataset == REAL and COLLECT in order.steps:
        _require_short_real_period(order.first, order.last)
    return plan_job(settings, order.dataset, order.first, order.last)


def _label_filings_by_llm(settings: Settings, dataset: str) -> dict:
    """그 자료 종류의 공시에 LLM 라벨을 붙인다. 한 번에 정한 건수까지만."""
    result = run_llm_labeling(settings_for(settings, dataset), load_categories(settings.categories_file),
                              source=FILING_SOURCE, limit=LLM_LABELS_PER_CLICK)
    return asdict(result)


@contextmanager
def _one_at_a_time(busy: threading.Lock) -> Iterator[None]:
    if not busy.acquire(blocking=False):
        raise HTTPException(status_code=409,
                            detail="앞의 일이 아직 끝나지 않았습니다. 끝난 뒤에 다시 눌러 주세요.")
    try:
        yield
    finally:
        busy.release()


def _add_reading_routes(app: FastAPI, settings: Settings) -> None:
    """읽기만 하는 주소: 화면 한 장과 현황."""

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE_FILE.read_text(encoding="utf-8")

    @app.get("/api/status")
    def status(dataset: str = DEMO) -> dict:
        try:
            return read_status(settings, dataset)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


def _add_working_routes(app: FastAPI, settings: Settings,
                        run_tests: Callable[[], CodeTestReport]) -> None:
    """일을 시키는 주소: 단계 실행, LLM 라벨, 코드 시험. JSON 요청만 받고, 한 번에 한 가지만 한다."""

    @app.post("/api/run", dependencies=[Depends(_require_json)])
    def run(order: RunOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                outcomes = run_steps(_plan(settings, order), order.steps)
            except ValueError as error:   # 요청이 맞지 않음: 아무것도 실행하지 않았다
                raise HTTPException(status_code=400, detail=str(error)) from error
        return {"all_done": all_done(outcomes), "outcomes": [asdict(outcome) for outcome in outcomes]}

    @app.post("/api/label_llm", dependencies=[Depends(_require_json)])
    def label_llm(order: LlmLabelOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                return _label_filings_by_llm(settings, order.dataset)
            except ValueError as error:   # 모르는 자료 종류: 아무것도 실행하지 않았다
                raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/tests", dependencies=[Depends(_require_json)])
    def tests() -> dict:
        with _one_at_a_time(app.state.busy):
            return asdict(run_tests())


def create_app(settings: Settings, *,
               code_tests: Callable[[], CodeTestReport] | None = None) -> FastAPI:
    """실행 화면의 서버를 만든다. code_tests는 "시험 실행"이 부를 것(시험에서는 가짜를 넣는다)."""
    app = FastAPI(title="공시 사건 분류", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.busy = threading.Lock()
    _add_reading_routes(app, settings)
    _add_working_routes(app, settings, code_tests or partial(run_code_tests, settings.repo_dir))
    return app
