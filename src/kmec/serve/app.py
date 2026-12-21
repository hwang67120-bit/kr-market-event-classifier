"""실행 화면: 웹 화면 한 장과 그 화면이 부르는 주소들.

    scripts/ui.bat            # 이 컴퓨터에서만 열림: http://127.0.0.1:8000  (리눅스: bash scripts/ui.sh)
    scripts/ui.bat --lan      # 집 안의 다른 컴퓨터에서도 열림

화면의 단추는 정해진 일만 한다: 공시 한 바퀴의 단계 실행, LLM 라벨 붙이기, 코드 시험 실행,
칸 묻기(적어 넣은 제목을 LLM이 어느 테마 칸에 넣는지 보기),
대화(말하듯 적은 것을 알아듣고, 저장된 뉴스 제목에서 찾아 답하기).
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
from kmec.pipelines.theme_ask import AskResult, ask_titles, one_line, read_theme_choices
from kmec.pipelines import news_chat
from kmec.pipelines.theme_chat import ChatReply, ChatResult, chat
from kmec.serve.code_tests import CodeTestReport, run_code_tests
from kmec.serve.status import LLM_LABELS_PER_CLICK, read_status

PAGE_FILE = Path(__file__).parent / "static" / "index.html"
# 화면에서 실제 공시를 한 번에 받을 수 있는 날 수. 실수로 긴 기간을 받는 것을 막는다.
MAX_REAL_DAYS_PER_RUN = 31
# 화면에서 한 번에 물을 수 있는 제목 수와 제목 하나의 길이. LLM을 오래 붙잡지 않게 한다.
MAX_TITLES_PER_ASK = 20
MAX_TITLE_LENGTH = 200
# 대화에서 말 한 번의 길이.
MAX_MESSAGE_LENGTH = 200


class RunOrder(BaseModel):
    """화면이 보내는 실행 요청."""
    dataset: str
    steps: list[str]
    first: date | None = None
    last: date | None = None


class LlmLabelOrder(BaseModel):
    """화면이 보내는 LLM 라벨 요청."""
    dataset: str


class ThemeAskOrder(BaseModel):
    """화면이 보내는 칸 묻기 요청."""
    titles: list[str]
    target: str | None = None    # 찾는 테마. 없으면 테마 함정 파일의 찾는 테마
    compare: bool = False        # 견줄 방식(LLM 예/아니오)의 답도 함께 받을지


class ChatOrder(BaseModel):
    """화면이 보내는 대화 요청."""
    dataset: str
    message: str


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


def _titles_to_ask(titles: list[str]) -> list[str]:
    """화면에서 온 제목을 한 줄씩으로 다듬고, 물어도 되는 만큼인지 본다."""
    cleaned = [title for title in map(one_line, titles) if title]
    if not cleaned:
        raise ValueError("물을 제목을 적어 주세요")
    if len(cleaned) > MAX_TITLES_PER_ASK:
        raise ValueError(f"한 번에 {MAX_TITLES_PER_ASK}개까지만 묻습니다 (적은 제목: {len(cleaned)}개)")
    longest = max(map(len, cleaned))
    if longest > MAX_TITLE_LENGTH:
        raise ValueError(f"제목 하나는 {MAX_TITLE_LENGTH}자까지입니다 (가장 긴 제목: {longest}자)")
    return cleaned


def _ask_result_for_page(result: AskResult) -> dict:
    answers = [{**asdict(answer), "methods_differ": answer.methods_differ} for answer in result.answers]
    return {**asdict(result), "answers": answers}


def _message_to_answer(message: str) -> str:
    """화면에서 온 말을 한 줄로 다듬고, 답해도 되는 길이인지 본다."""
    cleaned = one_line(message)
    if not cleaned:
        raise ValueError("하실 말을 적어 주세요")
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"말은 {MAX_MESSAGE_LENGTH}자까지입니다 (적은 말: {len(cleaned)}자)")
    return cleaned


def _reply_for_page(reply: ChatReply) -> dict:
    found = [{"date": news.pub_date.isoformat(), "company": news.corp_name, "title": news.title}
             for news in reply.found]
    return {"message": reply.message, "kind": reply.kind, "stocks": list(reply.stocks),
            "theme": reply.theme, "looked": reply.looked,
            "found_count": reply.found_count, "text": reply.text, "found": found}


def _chat_result_for_page(result: ChatResult) -> dict:
    reply = _reply_for_page(result.reply) if result.reply is not None else None
    return {"model": result.model, "stop_reason": result.stop_reason, "reply": reply}


def _news_chat_result_for_page(result: news_chat.ChatResult) -> dict:
    """새 대화의 답. 화면이 쓰는 이름은 옛 대화의 답과 같게 둔다 (message, text, found)."""
    reply = result.reply
    if reply is None:
        return {"model": result.model, "stop_reason": result.stop_reason, "reply": None}
    found = [{"date": news.pub_date.isoformat(), "company": news.company, "title": news.title}
             for news in reply.found]
    return {"model": result.model, "stop_reason": None,
            "reply": {"message": reply.message, "kind": reply.kind, "text": reply.text, "found": found,
                      "found_count": reply.found_count, "checked": reply.checked,
                      "not_understood": reply.understood.not_understood}}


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
    """읽기만 하는 주소: 화면 한 장, 현황, 칸 묻기에서 고를 수 있는 것."""

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE_FILE.read_text(encoding="utf-8")

    @app.get("/api/status")
    def status(dataset: str = DEMO) -> dict:
        try:
            return read_status(settings, dataset)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/api/theme")
    def theme() -> dict:
        try:
            return asdict(read_theme_choices(settings))
        except ValueError as error:   # 테마 함정 파일이 없거나 규칙에 맞지 않음
            raise HTTPException(status_code=400, detail=str(error)) from error


def _add_working_routes(app: FastAPI, settings: Settings,
                        run_tests: Callable[[], CodeTestReport]) -> None:
    """일을 시키는 주소: 단계 실행, LLM 라벨, 코드 시험, 칸 묻기, 대화. JSON 요청만 받고, 한 번에 한 가지만 한다."""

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

    @app.post("/api/theme_ask", dependencies=[Depends(_require_json)])
    def theme_ask(order: ThemeAskOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                result = ask_titles(settings, _titles_to_ask(order.titles), target=order.target,
                                    compare=order.compare)
            except ValueError as error:   # 제목이 없거나 너무 많음, 모르는 테마: 아무것도 묻지 않았다
                raise HTTPException(status_code=400, detail=str(error)) from error
        return _ask_result_for_page(result)

    @app.post("/api/theme_chat", dependencies=[Depends(_require_json)])
    def theme_chat(order: ChatOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                result = chat(settings_for(settings, order.dataset), _message_to_answer(order.message))
            except ValueError as error:   # 말이 없거나 너무 김, 모르는 자료 종류: 아무것도 묻지 않았다
                raise HTTPException(status_code=400, detail=str(error)) from error
        return _chat_result_for_page(result)

    @app.post("/api/news_chat", dependencies=[Depends(_require_json)])
    def news_chat_route(order: ChatOrder) -> dict:
        with _one_at_a_time(app.state.busy):
            try:
                result = news_chat.chat(settings_for(settings, order.dataset), _message_to_answer(order.message))
            except ValueError as error:   # 말이 없거나 너무 김, 모르는 자료 종류: 아무것도 묻지 않았다
                raise HTTPException(status_code=400, detail=str(error)) from error
        return _news_chat_result_for_page(result)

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
