"""실행 화면의 주소들을 시험한다. 인터넷을 쓰지 않는다."""
import shutil
from datetime import date
from pathlib import Path

import pytest
import json
from datetime import datetime

from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article
from fastapi.testclient import TestClient

from kmec.collect.http import RequestBudget, Throttle
from kmec.collect.news import NaverNewsClient

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.serve import app as app_module
from kmec.serve.app import (
    MAX_MESSAGE_LENGTH,
    MAX_REAL_DAYS_PER_RUN,
    MAX_TITLE_LENGTH,
    MAX_TITLES_PER_ASK,
    create_app,
)
from kmec.serve.code_tests import CodeTestReport
from kmec.pipelines.confirm_theme import run_theme_confirming
from kmec.pipelines.label_theme import run_theme_labeling
from kmec.store.db import add_document, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_STEPS = ["collect", "normalize", "label_rules"]
PASSING = CodeTestReport(ok=True, passed=7, failed=0, seconds=1.5, summary="7 passed in 1.50s",
                         failed_tests=())
SECRET_KEY = "0123456789abcdef0123456789abcdef01234567"   # 지어낸 값


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓이고, 인증키는 없다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))   # 이 컴퓨터만의 설정은 가져오지 않는다
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def app(settings):
    return create_app(settings, code_tests=lambda: PASSING)


@pytest.fixture
def client(app):
    return TestClient(app)


def run(client, dataset="demo", steps=ALL_STEPS, **period):
    return client.post("/api/run", json={"dataset": dataset, "steps": steps, **period})


# ── 화면 ──────────────────────────────────────────────────────────────────────

def test_page_is_served(client):
    response = client.get("/admin")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "공시 사건 분류" in response.text


@pytest.mark.parametrize("path", ["/", "/admin"])
def test_page_loads_nothing_from_other_sites(client, path):
    """인터넷이 없어도 화면이 그대로 떠야 한다."""
    page = client.get(path).text
    assert "http://" not in page and "https://" not in page


def test_page_has_every_button(client):
    page = client.get("/admin").text
    for label in ("한 바퀴 실행", ">수집<", ">정제<", ">규칙 라벨<", ">LLM 라벨<", ">시험 실행<", ">견본 자료<", ">실제 공시<",
                  ">칸 묻기<", ">답 지우기<", ">보내기<", ">대화 지우기<"):
        assert label in page


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_description_pages_are_off(client, path):
    assert client.get(path).status_code == 404


# ── 현황 ──────────────────────────────────────────────────────────────────────

def test_status_starts_empty_and_creates_nothing(client, repo):
    status = client.get("/api/status").json()
    assert status["dataset"] == "demo"
    assert status["counts"] == {"raw": 0, "documents": 0, "excluded": 0, "labels": 0}
    assert [step["state"] for step in status["steps"]] == ["never", "never", "never"]
    assert status["events"] == []
    assert not (repo / "data").exists()


def test_status_of_an_unknown_dataset_is_refused(client):
    response = client.get("/api/status", params={"dataset": "sample"})
    assert response.status_code == 400
    assert "자료 종류" in response.json()["detail"]


# ── 실행 ──────────────────────────────────────────────────────────────────────

def test_demo_cycle_from_the_screen(client):
    response = run(client)
    assert response.status_code == 200
    answer = response.json()
    assert answer["all_done"] is True
    assert [(outcome["step"], outcome["status"]) for outcome in answer["outcomes"]] == [
        ("collect", "done"), ("normalize", "done"), ("label_rules", "done")]

    status = client.get("/api/status", params={"dataset": "demo"}).json()
    counts = status["counts"]
    assert counts == {"raw": 40, "documents": 38, "excluded": 2, "labels": 38}
    assert counts["raw"] == counts["documents"] + counts["excluded"]
    assert sum(category["count"] for category in status["by_category"]) == counts["labels"]
    assert [step["state"] for step in status["steps"]] == ["done", "done", "done"]
    assert len(status["events"]) == 38


def test_demo_cycle_leaves_real_data_untouched(client, settings):
    run(client)
    real = client.get("/api/status", params={"dataset": "real"}).json()
    assert real["counts"] == {"raw": 0, "documents": 0, "excluded": 0, "labels": 0}
    assert not settings.db_file.exists()
    assert not settings.raw_dir.exists()


def test_one_step_from_the_screen(client):
    answer = run(client, steps=["collect"]).json()
    assert [(outcome["step"], outcome["status"]) for outcome in answer["outcomes"]] == [("collect", "done")]
    counts = client.get("/api/status").json()["counts"]
    assert counts == {"raw": 40, "documents": 0, "excluded": 0, "labels": 0}


def test_real_collect_without_a_key_shows_where_and_why_it_stopped(client):
    response = run(client, "real", first="2026-01-02", last="2026-01-02")
    assert response.status_code == 200
    answer = response.json()
    assert answer["all_done"] is False
    assert [(outcome["step"], outcome["status"]) for outcome in answer["outcomes"]] == [
        ("collect", "failed"), ("normalize", "skipped"), ("label_rules", "skipped")]
    assert answer["outcomes"][0]["error"].startswith("MissingSecret: DART_API_KEY")

    collect_step = client.get("/api/status", params={"dataset": "real"}).json()["steps"][0]
    assert collect_step["state"] == "failed"
    assert collect_step["error"].startswith("MissingSecret")


def test_real_steps_after_collect_run_without_a_period(client):
    answer = run(client, "real", steps=["normalize", "label_rules"]).json()
    assert answer["all_done"] is True


@pytest.mark.parametrize("order, expected", [
    ({"dataset": "sample", "steps": ALL_STEPS}, "자료 종류"),
    ({"dataset": "demo", "steps": []}, "단계"),
    ({"dataset": "demo", "steps": ["predict"]}, "모르는 단계"),
    ({"dataset": "demo", "steps": ["normalize", "collect"]}, "순서"),
    ({"dataset": "demo", "steps": ALL_STEPS, "first": "2026-01-02", "last": "2026-01-02"}, "견본"),
    ({"dataset": "real", "steps": ALL_STEPS}, "시작일과 종료일"),
    ({"dataset": "real", "steps": ["collect"], "first": "2026-01-02"}, "시작일과 종료일"),
    ({"dataset": "real", "steps": ALL_STEPS, "first": "2026-01-03", "last": "2026-01-02"}, "보다 뒤"),
    ({"dataset": "real", "steps": ALL_STEPS, "first": "2026-01-01", "last": "2026-02-01"}, "31일까지만"),
])
def test_orders_that_make_no_sense_are_refused_before_anything_runs(client, repo, order, expected):
    response = client.post("/api/run", json=order)
    assert response.status_code == 400
    assert expected in response.json()["detail"]
    assert not (repo / "data").exists()


def test_real_period_limit_is_one_month(client):
    assert MAX_REAL_DAYS_PER_RUN == 31
    # 31일은 받는다 (인증키가 없으니 수집에서 멈추지만, 기간 때문에 거절되지는 않는다)
    response = run(client, "real", first="2026-01-01", last="2026-01-31")
    assert response.status_code == 200


@pytest.mark.parametrize("body", [{}, {"dataset": "demo"}, {"dataset": "demo", "steps": "collect"},
                                  {"dataset": "demo", "steps": ALL_STEPS, "first": "어제"}])
def test_malformed_orders_are_refused(client, repo, body):
    assert client.post("/api/run", json=body).status_code == 422
    assert not (repo / "data").exists()


# ── 다른 사이트가 몰래 누르지 못하게 ──────────────────────────────────────────

@pytest.mark.parametrize("path", ["/api/run", "/api/label_llm", "/api/tests", "/api/theme_ask",
                                  "/api/theme_chat", "/api/news_chat"])
def test_only_json_requests_may_start_work(repo, path):
    called = []
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: called.append(1)))
    form = client.post(path, data={"dataset": "demo", "steps": "collect"})
    plain = client.post(path, content='{"dataset": "demo", "steps": ["collect"]}',
                        headers={"content-type": "text/plain"})
    assert (form.status_code, plain.status_code) == (415, 415)
    assert called == []
    assert not (repo / "data").exists()


# ── 한 번에 한 가지 일 ────────────────────────────────────────────────────────

@pytest.mark.parametrize("path, body", [("/api/run", {"dataset": "demo", "steps": ALL_STEPS}),
                                        ("/api/label_llm", {"dataset": "demo"}),
                                        ("/api/tests", {}),
                                        ("/api/theme_ask", {"titles": ["지어낸 제목"]}),
                                        ("/api/theme_chat", {"dataset": "demo", "message": "지어낸 말"}),
                                        ("/api/news_chat", {"dataset": "demo", "message": "지어낸 말"})])
def test_work_is_refused_while_other_work_is_running(app, client, repo, path, body):
    assert app.state.busy.acquire(blocking=False)
    try:
        response = client.post(path, json=body)
    finally:
        app.state.busy.release()
    assert response.status_code == 409
    assert "끝나지 않았습니다" in response.json()["detail"]
    assert not (repo / "data").exists()


def test_work_can_start_again_after_a_refused_order(app, client):
    assert client.post("/api/run", json={"dataset": "demo", "steps": []}).status_code == 400
    assert run(client).status_code == 200
    assert not app.state.busy.locked()


# ── 코드 시험 ─────────────────────────────────────────────────────────────────

def test_tests_button_reports_the_result(client):
    response = client.post("/api/tests", json={})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "passed": 7, "failed": 0, "seconds": 1.5,
                               "summary": "7 passed in 1.50s", "failed_tests": []}


def test_tests_button_runs_the_tests_of_this_repository(settings, monkeypatch):
    asked = []

    def fake_run_code_tests(repo_dir):
        asked.append(repo_dir)
        return PASSING

    monkeypatch.setattr(app_module, "run_code_tests", fake_run_code_tests)
    TestClient(create_app(settings)).post("/api/tests", json={})
    assert asked == [settings.repo_dir]


# ── 인증키 ────────────────────────────────────────────────────────────────────

def test_key_is_reported_as_present_but_never_shown(client, monkeypatch):
    assert client.get("/api/status").json()["has_api_key"] is False
    monkeypatch.setenv("DART_API_KEY", SECRET_KEY)
    response = client.get("/api/status", params={"dataset": "real"})
    assert response.json()["has_api_key"] is True
    assert SECRET_KEY not in response.text


def test_key_in_the_env_file_counts_as_present(client, repo):
    (repo / ".env").write_text(f"DART_API_KEY={SECRET_KEY}\n", encoding="utf-8")
    response = client.get("/api/status")
    assert response.json()["has_api_key"] is True
    assert SECRET_KEY not in response.text


def test_period_dates_reach_the_cycle(client, monkeypatch):
    """화면이 보낸 날짜가 그대로 한 바퀴에 전해진다."""
    seen = []
    real_plan_job = app_module.plan_job

    def recording_plan_job(settings, dataset, first, last):
        seen.append((dataset, first, last))
        return real_plan_job(settings, dataset, first, last)

    monkeypatch.setattr(app_module, "plan_job", recording_plan_job)
    run(client, "real", steps=["collect"], first="2026-01-02", last="2026-01-05")
    assert seen == [("real", date(2026, 1, 2), date(2026, 1, 5))]


# ── LLM 라벨 (가짜 Ollama) ──────────────────────────────────────────────────

LLM_LABELER = "llm:fake-model-1b:p1"


def said(category: str) -> str:
    return f'{{"category": "{category}"}}'


@pytest.fixture
def llm_server(repo):
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(fake.settings_text(), encoding="utf-8")
    yield fake
    fake.stop()


@pytest.fixture
def llm_client(llm_server, repo):
    """가짜 Ollama를 보는 설정으로 만든 화면."""
    return TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))


def label_llm(client, dataset="demo"):
    return client.post("/api/label_llm", json={"dataset": dataset})


def test_llm_button_labels_the_filings_and_the_status_shows_them(llm_client, llm_server):
    run(llm_client)
    llm_server.chat_replies += [chat_reply(said("other"))] * 38
    response = label_llm(llm_client)
    assert response.status_code == 200
    answer = response.json()
    assert (answer["labeler"], answer["stop_reason"]) == (LLM_LABELER, None)
    assert (answer["counts"]["labeled"], answer["counts"]["parse_fail"], answer["counts"]["remaining"]) == (38, 0, 0)

    status = llm_client.get("/api/status").json()
    llm = status["llm"]
    assert (llm["labeler"], llm["state"], llm["labels"], llm["remaining"]) == (LLM_LABELER, "done", 38, 0)
    assert llm["compared"] == 38
    assert llm["same_as_rules"] == sum(1 for event in status["events"] if event["category"] == "other") > 0
    assert {event["llm_category"] for event in status["events"]} == {"other"}
    assert status["counts"]["labels"] == 38                    # 규칙 라벨은 그대로다


def test_llm_button_labels_only_so_many_per_click(llm_client, llm_server, monkeypatch):
    monkeypatch.setattr(app_module, "LLM_LABELS_PER_CLICK", 5)
    run(llm_client)
    llm_server.chat_replies += [chat_reply(said("other"))] * 38
    first = label_llm(llm_client).json()["counts"]
    assert (first["labeled"], first["remaining"]) == (5, 33)
    second = label_llm(llm_client).json()["counts"]             # 다시 누르면 남은 것부터 이어서
    assert (second["labeled"], second["remaining"]) == (5, 28)
    assert len(llm_server.chat_bodies) == 10


def test_one_click_labels_at_most_fifty(llm_client):
    assert app_module.LLM_LABELS_PER_CLICK == 50
    assert llm_client.get("/api/status").json()["llm"]["labels_per_click"] == 50


def test_llm_button_asks_about_the_filing_titles(llm_client, llm_server, monkeypatch):
    monkeypatch.setattr(app_module, "LLM_LABELS_PER_CLICK", 1)
    run(llm_client)
    llm_server.chat_replies.append(chat_reply(said("other")))
    label_llm(llm_client)
    sent = llm_server.chat_bodies[0]
    assert sent["model"] == "fake-model:1b" and sent["options"]["temperature"] == 0
    assert sent["messages"][1]["content"].startswith("제목: ")


def test_llm_button_says_why_it_stopped_when_the_server_is_off(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))
    run(client)
    response = label_llm(client)
    assert response.status_code == 200
    answer = response.json()
    assert "Ollama에 닿지 못했습니다" in answer["stop_reason"]
    assert answer["counts"]["labeled"] == 0
    llm = client.get("/api/status").json()["llm"]
    assert llm["state"] == "failed" and "Ollama에 닿지 못했습니다" in llm["error"]
    assert (llm["labels"], llm["remaining"]) == (0, 38)


def test_llm_button_keeps_what_it_labeled_before_the_server_went_away(llm_client, llm_server):
    run(llm_client)
    llm_server.chat_replies += [chat_reply(said("other"))] * 2      # 세 번째부터는 준비한 답이 없어 Ollama가 오류로 답한다
    answer = label_llm(llm_client).json()
    assert "3번 물었지만 답을 받지 못했습니다" in answer["stop_reason"]
    assert answer["counts"]["labeled"] == 2
    llm = llm_client.get("/api/status").json()["llm"]
    assert (llm["state"], llm["labels"], llm["remaining"]) == ("failed", 2, 36)


def test_llm_button_without_filings_labels_nothing(llm_client, llm_server):
    answer = label_llm(llm_client).json()
    assert (answer["stop_reason"], answer["counts"]["labeled"], answer["counts"]["remaining"]) == (None, 0, 0)
    assert llm_server.chat_bodies == []


def test_llm_labels_of_demo_filings_stay_out_of_the_real_data(llm_client, llm_server):
    run(llm_client)
    llm_server.chat_replies += [chat_reply(said("other"))] * 38
    label_llm(llm_client)
    real = llm_client.get("/api/status", params={"dataset": "real"}).json()
    assert (real["llm"]["labels"], real["llm"]["state"]) == (0, "never")


def test_llm_button_refuses_an_unknown_dataset(llm_client, llm_server, repo):
    response = label_llm(llm_client, dataset="sample")
    assert response.status_code == 400 and "자료 종류" in response.json()["detail"]
    assert llm_server.received == [] and not (repo / "data").exists()
    assert label_llm(llm_client).status_code == 200            # 거절한 뒤에도 다시 일할 수 있다


def test_llm_order_without_a_dataset_is_refused(llm_client):
    assert llm_client.post("/api/label_llm", json={}).status_code == 422


# ── 칸 묻기 ───────────────────────────────────────────────────────────────────
# 칸은 저장소의 첫째 테마 함정(configs/theme_traps_1.toml)에 적힌 묶음이다. 제목은 시험용으로 지어낸 것이다.
ROOF, BLADE = "가나다, 옥상 발전 설비 수주", "라마바, 날개 공장 준공"


def chose(answer: str) -> tuple[int, bytes]:
    return chat_reply(f'{{"answer": "{answer}"}}')


def theme_ask(client, titles, **order):
    return client.post("/api/theme_ask", json={"titles": titles, **order})


def test_theme_choices_are_shown_without_asking_the_model(llm_client, llm_server):
    choices = llm_client.get("/api/theme").json()
    assert choices["default_target"] == "태양광" and choices["traps_file"] == "theme_traps_1.toml"
    assert choices["themes"] == ["태양광", "풍력", "수력", "태양열", "천연에너지 일반", "원자력·수소"]
    assert choices["buckets"] == [*choices["themes"], "관계없음"]
    assert llm_server.received == []


def test_theme_choices_say_when_the_trap_file_is_missing(client, repo):
    (repo / "configs" / "theme_traps_1.toml").unlink()
    response = client.get("/api/theme")
    assert response.status_code == 400 and "테마 함정 파일이 없습니다" in response.json()["detail"]


def test_theme_button_asks_each_title_and_shows_its_bucket(llm_client, llm_server, repo):
    llm_server.chat_replies += [chose("태양광"), chose("풍력")]
    response = theme_ask(llm_client, [ROOF, BLADE])
    assert response.status_code == 200
    answer = response.json()
    assert (answer["model"], answer["target"], answer["stop_reason"]) == ("fake-model:1b", "태양광", None)
    assert answer["answers"] == [
        {"title": ROOF, "bucket": "태양광", "kept": True, "yes_no": None, "kept_by_yes_no": None,
         "methods_differ": False},
        {"title": BLADE, "bucket": "풍력", "kept": False, "yes_no": None, "kept_by_yes_no": None,
         "methods_differ": False},
    ]
    sent = llm_server.chat_bodies
    assert [body["messages"][1]["content"] for body in sent] == [f"제목: {ROOF}", f"제목: {BLADE}"]
    assert sent[0]["format"]["properties"]["answer"]["enum"][-1] == "관계없음"
    assert not (repo / "data").exists() and not (repo / "results").exists()   # 아무것도 적어 두지 않는다


def test_theme_button_can_look_for_another_theme_and_compare_methods(llm_client, llm_server):
    llm_server.chat_replies += [chose("태양광"), chose("예"), chose("풍력"), chose("예")]
    answer = theme_ask(llm_client, [ROOF, BLADE], target="풍력", compare=True).json()
    roof, blade = answer["answers"]
    assert answer["target"] == "풍력"
    assert (roof["kept"], roof["yes_no"], roof["kept_by_yes_no"], roof["methods_differ"]) == (False, "예", True, True)
    assert (blade["kept"], blade["kept_by_yes_no"], blade["methods_differ"]) == (True, True, False)
    assert '"풍력" 테마의 기사인지' in llm_server.chat_bodies[1]["messages"][0]["content"]


def test_theme_titles_are_tidied_before_asking(llm_client, llm_server):
    llm_server.chat_replies += [chose("태양광")]
    answer = theme_ask(llm_client, ["  ", f" 가나다,\n옥상   발전 설비 수주 ", ""]).json()
    assert [each["title"] for each in answer["answers"]] == [ROOF]
    assert len(llm_server.chat_bodies) == 1


@pytest.mark.parametrize("order, reason", [
    ({"titles": []}, "물을 제목을 적어 주세요"),
    ({"titles": ["  ", "\n"]}, "물을 제목을 적어 주세요"),
    ({"titles": [f"제목 {number}" for number in range(MAX_TITLES_PER_ASK + 1)]}, "한 번에 20개까지만 묻습니다"),
    ({"titles": ["가" * (MAX_TITLE_LENGTH + 1)]}, "제목 하나는 200자까지입니다"),
    ({"titles": [ROOF], "target": "전기차"}, "그 이름의 칸이 없습니다: 전기차"),
])
def test_theme_orders_that_make_no_sense_are_refused_before_asking(llm_client, llm_server, order, reason):
    response = llm_client.post("/api/theme_ask", json=order)
    assert response.status_code == 400 and reason in response.json()["detail"]
    assert llm_server.received == []


def test_as_many_titles_as_the_limit_are_asked(llm_client, llm_server):
    llm_server.chat_replies += [chose("관계없음")] * MAX_TITLES_PER_ASK
    titles = [f"제목 {number}" for number in range(MAX_TITLES_PER_ASK)]
    assert len(theme_ask(llm_client, titles).json()["answers"]) == MAX_TITLES_PER_ASK


@pytest.mark.parametrize("body", [{}, {"titles": ROOF}, {"titles": [ROOF], "compare": "가끔"}])
def test_malformed_theme_orders_are_refused(llm_client, llm_server, body):
    assert llm_client.post("/api/theme_ask", json=body).status_code == 422
    assert llm_server.received == []


def test_theme_button_says_why_it_stopped_when_the_server_is_off(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))
    response = theme_ask(client, [ROOF])
    assert response.status_code == 200
    answer = response.json()
    assert "Ollama에 닿지 못했습니다" in answer["stop_reason"]
    assert answer["answers"] == [] and answer["target"] == "태양광"


def test_theme_button_keeps_the_answers_it_got_before_the_server_went_away(llm_client, llm_server):
    llm_server.chat_replies += [chose("태양광")]                  # 둘째 제목의 답은 준비하지 않았다
    answer = theme_ask(llm_client, [ROOF, BLADE]).json()
    assert [each["title"] for each in answer["answers"]] == [ROOF]
    assert answer["stop_reason"]


def test_work_can_start_again_after_a_refused_theme_order(app, client):
    assert theme_ask(client, []).status_code == 400
    assert not app.state.busy.locked()


# ── 대화 ──────────────────────────────────────────────────────────────────────
# 테마는 저장소의 첫째 테마 함정에 적힌 묶음이다. 말, 회사, 뉴스 제목은 시험용으로 지어낸 것이다.
WANTS_SUN = "햇빛으로 전기 만드는 회사 소식 있어?"


def theme_chat(client, message=WANTS_SUN, dataset="demo"):
    return client.post("/api/theme_chat", json={"dataset": dataset, "message": message})


def store_demo_news(settings, *titles: str) -> None:
    """견본 자료의 DB에 뉴스를 넣는다. 뒤에 적은 제목일수록 날짜가 늦다."""
    conn = connect(settings.for_demo().db_file)
    for number, title in enumerate(titles):
        doc_id = news_doc_id("000001", f"https://news.example.invalid/{number}")
        add_document(conn, Document(doc_id, "news", "000001", f"회사{number}", title, date(2026, 1, 2 + number)),
                     raw_key=doc_id)
    conn.close()


def test_chat_says_there_is_no_news_when_none_is_stored(llm_client, llm_server, repo):
    llm_server.chat_replies += [chose("태양광")]
    response = theme_chat(llm_client)
    assert response.status_code == 200
    answer = response.json()
    assert (answer["model"], answer["stop_reason"]) == ("fake-model:1b", None)
    assert answer["reply"] == {
        "message": WANTS_SUN, "kind": "no_news", "stocks": [], "theme": "태양광", "looked": 0, "found_count": 0,
        "found": [],
        "text": '"태양광" 이야기를 찾으시는군요. 저장된 뉴스가 없어서 알려 드릴 것이 없습니다.'}
    assert len(llm_server.chat_bodies) == 1                       # 알아듣는 물음 한 번뿐
    assert not (repo / "data").exists()                           # 아무것도 만들지 않는다


def test_chat_says_when_it_did_not_understand(llm_client, llm_server, settings):
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주")
    llm_server.chat_replies += [chose("관계없음")]
    reply = theme_chat(llm_client, "요즘 뜨는 주식 알려 줘").json()["reply"]
    assert (reply["kind"], reply["theme"], reply["found"]) == ("not_understood", None, [])
    assert reply["text"].startswith("무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 태양광, 풍력,")
    assert "종목은 이름을 적으면 찾습니다: " in reply["text"]
    assert len(llm_server.chat_bodies) == 1                       # 뉴스 제목은 묻지 않았다


def label_demo_news(repo, llm_server, *buckets: str) -> None:
    """견본 자료의 뉴스에 테마 라벨과 테마 확인을 붙인다. 모델이 오래된 뉴스부터 차례로 그 칸들을 고르고,
    확인하는 모델은 모두 "예"라고 답한 것으로 꾸민다."""
    settings = load_settings(repo / "configs").for_demo()
    llm_server.chat_replies += [chose(bucket) for bucket in buckets]
    result = run_theme_labeling(settings)
    assert result.stop_reason is None and result.counts["labeled"] == len(buckets)
    llm_server.chat_replies += [chose("예") for _ in buckets]
    confirmed = run_theme_confirming(settings)
    assert confirmed.stop_reason is None and confirmed.counts["asked"] == len(buckets)
    llm_server.received.clear()


def test_chat_shows_the_stored_news_of_the_theme(llm_client, llm_server, settings, repo):
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주", "라마바, 날개 공장 준공")
    label_demo_news(repo, llm_server, "태양광", "풍력")
    llm_server.chat_replies += [chose("태양광")]
    reply = theme_chat(llm_client).json()["reply"]
    assert (reply["kind"], reply["theme"], reply["looked"], reply["found_count"]) == ("found", "태양광", 2, 1)
    assert reply["found"] == [{"date": "2026-01-02", "company": "회사0", "title": "가나다, 옥상 발전 설비 수주"}]
    assert reply["text"].endswith("저장된 뉴스 2건을 모두 살펴 1건을 찾았습니다.")
    assert len(llm_server.chat_bodies) == 1                       # 말만 물었다. 뉴스 제목은 묻지 않았다


def test_chat_finds_the_news_of_a_named_stock(llm_client, llm_server, settings, repo):
    (repo / "configs" / "stocks.toml").write_text(
        '[[stocks]]\ncode = "000001"\nname = "가람전자"\n\n[[stocks]]\ncode = "000002"\nname = "나래중공업"\n',
        encoding="utf-8")
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주", "라마바, 날개 공장 준공")       # 둘 다 종목 000001의 뉴스
    llm_server.chat_replies += [chose("관계없음"), chose("관계없음")]
    reply = theme_chat(llm_client, "가람전자 뉴스 알려줘").json()["reply"]
    assert (reply["kind"], reply["stocks"], reply["theme"]) == ("found", ["가람전자"], None)
    assert (reply["looked"], reply["found_count"]) == (2, 2)                                  # 테마 라벨이 없어도 찾는다
    assert [found["title"] for found in reply["found"]] == ["라마바, 날개 공장 준공", "가나다, 옥상 발전 설비 수주"]
    assert reply["text"] == '"가람전자" 뉴스를 찾으시는군요. 저장된 뉴스 2건을 모두 살펴 2건을 찾았습니다.'
    assert llm_server.chat_bodies[-1]["messages"][1]["content"] == "제목: 뉴스 알려줘"         # 종목 이름은 빼고 물었다
    nothing = theme_chat(llm_client, "나래중공업 뉴스 알려줘").json()["reply"]
    assert (nothing["kind"], nothing["stocks"], nothing["found"]) == ("no_match", ["나래중공업"], [])


def test_chat_says_when_the_stored_news_have_no_theme_labels_yet(llm_client, llm_server, settings):
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주")
    llm_server.chat_replies += [chose("태양광")]
    reply = theme_chat(llm_client).json()["reply"]
    assert (reply["kind"], reply["looked"], reply["found"]) == ("not_labeled", 0, [])
    assert reply["text"].endswith("저장된 뉴스 1건을 아직 테마별로 나눠 두지 않아서 살피지 못했습니다.")


def test_chat_reads_the_news_of_the_chosen_dataset_only(llm_client, llm_server, settings):
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주")
    llm_server.chat_replies += [chose("태양광")]
    assert theme_chat(llm_client, dataset="real").json()["reply"]["kind"] == "no_news"


def test_a_chat_message_is_tidied_before_asking(llm_client, llm_server):
    llm_server.chat_replies += [chose("태양광")]
    assert theme_chat(llm_client, "  햇빛으로\n전기   만드는 곳 ").json()["reply"]["message"] == "햇빛으로 전기 만드는 곳"
    assert llm_server.chat_bodies[0]["messages"][1]["content"] == "제목: 햇빛으로 전기 만드는 곳"


@pytest.mark.parametrize("order, reason", [
    ({"dataset": "demo", "message": ""}, "하실 말을 적어 주세요"),
    ({"dataset": "demo", "message": " \n "}, "하실 말을 적어 주세요"),
    ({"dataset": "demo", "message": "가" * (MAX_MESSAGE_LENGTH + 1)}, "말은 200자까지입니다 (적은 말: 201자)"),
    ({"dataset": "sample", "message": WANTS_SUN}, "자료 종류"),
])
def test_chat_orders_that_make_no_sense_are_refused_before_asking(llm_client, llm_server, repo, order, reason):
    response = llm_client.post("/api/theme_chat", json=order)
    assert response.status_code == 400 and reason in response.json()["detail"]
    assert llm_server.received == [] and not (repo / "data").exists()


def test_a_chat_message_as_long_as_the_limit_is_answered(llm_client, llm_server):
    llm_server.chat_replies += [chose("관계없음")]
    assert theme_chat(llm_client, "가" * MAX_MESSAGE_LENGTH).json()["reply"]["kind"] == "not_understood"


@pytest.mark.parametrize("body", [{}, {"dataset": "demo"}, {"message": WANTS_SUN},
                                  {"dataset": "demo", "message": [WANTS_SUN]}])
def test_malformed_chat_orders_are_refused(llm_client, llm_server, body):
    assert llm_client.post("/api/theme_chat", json=body).status_code == 422
    assert llm_server.received == []


def test_chat_says_why_it_stopped_when_the_server_is_off(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))
    response = theme_chat(client)
    assert response.status_code == 200
    answer = response.json()
    assert "Ollama에 닿지 못했습니다" in answer["stop_reason"] and answer["reply"] is None


def test_chat_gives_a_reason_when_the_server_does_not_answer_the_message(llm_client, llm_server, settings):
    store_demo_news(settings, "가나다, 옥상 발전 설비 수주")              # 말의 답을 준비하지 않았다
    answer = theme_chat(llm_client).json()
    assert answer["reply"] is None and answer["stop_reason"]


def test_work_can_start_again_after_a_refused_chat_order(app, client):
    assert theme_chat(client, "").status_code == 400
    assert not app.state.busy.locked()


# ── 새 대화 (조건을 버리지 않는다) ────────────────────────────────────────────

def news_chat(client, message, dataset="demo"):
    return client.post("/api/news_chat", json={"dataset": dataset, "message": message})


SAMSUNG_CODE = "005930"       # configs/stocks.toml 의 삼성전자


def store_samsung_news(settings, *titles: str) -> None:
    """견본 자료의 DB에 삼성전자를 검색해 받은 것처럼 뉴스를 넣는다. 뒤에 적은 제목일수록 날짜가 늦다."""
    conn = connect(settings.for_demo().db_file)
    for number, title in enumerate(titles):
        doc_id = news_doc_id(SAMSUNG_CODE, f"https://news.example.invalid/{number}")
        add_document(conn, Document(doc_id, "news", SAMSUNG_CODE, "삼성전자", title, date(2026, 1, 2 + number)),
                     raw_key=doc_id)
    conn.close()


def test_the_page_talks_to_the_new_chat(client):
    page = client.get("/admin").text
    assert '"/api/news_chat"' in page and '"/api/theme_chat"' not in page


def test_news_chat_keeps_the_condition_after_the_stock(llm_client, llm_server, settings):
    """종목 이름이 든 제목 가운데, 말한 낱말의 태그가 붙지 않은 것은 나오지 않는다. 지어낸 제목이다."""
    store_samsung_news(settings, "삼성전자, 새 공장 착공", "삼성전자, 지역 행사 후원", "반도체주 강세에 지수 상승")
    response = news_chat(llm_client, "삼성전자 뉴스")
    assert response.status_code == 200
    reply = response.json()["reply"]
    assert (reply["kind"], reply["found_count"], reply["not_understood"]) == ("found", 2, "")
    assert reply["found"][0] == {"date": "2026-01-03", "company": "삼성전자", "title": "삼성전자, 지역 행사 후원"}
    assert reply["text"].startswith("알아들은 조건: 종목 삼성전자\n")

    narrowed = news_chat(llm_client, "삼성전자 HBM 뉴스").json()["reply"]
    assert narrowed["kind"] == "not_checked" and narrowed["found"] == []      # 태그를 붙이지 않은 뉴스를 찾은 척하지 않는다
    assert "태그가 아직 붙지 않아 살피지 못한 뉴스가 2건" in narrowed["text"]
    assert llm_server.chat_bodies == []                                       # 낱말로 알아들어 LLM에 묻지 않았다


def test_news_chat_says_when_it_did_not_understand(llm_client, llm_server, settings):
    store_samsung_news(settings, "삼성전자, 새 공장 착공")
    llm_server.chat_replies += [chat_reply('{"answers": []}')]
    reply = news_chat(llm_client, "요즘 뜨는 주식 알려줘").json()["reply"]
    assert (reply["kind"], reply["found"], reply["checked"]) == ("not_understood", [], 0)


def test_news_chat_reports_a_stopped_server(repo):
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))
    answer = news_chat(client, "요즘 뜨는 주식 알려줘").json()
    assert answer["reply"] is None and answer["stop_reason"]


@pytest.mark.parametrize("message", ["", "   ", "가" * 201])
def test_news_chat_refuses_an_empty_or_too_long_message(llm_client, llm_server, message):
    assert news_chat(llm_client, message).status_code == 400
    assert llm_server.received == []


# ── 말로 묻는 화면 (가짜 Ollama, 가짜 네이버) ─────────────────────────────────

def picked(kind: str, *calls: tuple[str, str]) -> tuple[int, bytes]:
    """도구 고르기에서 모델이 그렇게 고른 것처럼 꾸민 답."""
    return chat_reply(json.dumps({"kind": kind, "calls": [{"tool": tool, "text": text} for tool, text in calls]},
                                 ensure_ascii=False))


def ask_helper(client, message: str, where: str | None = None):
    return client.post("/api/helper", json={"message": message} | ({} if where is None else {"where": where}))


def fake_news_source(articles_by_words: dict, limit: int = 5):
    naver = FakeNaver(articles_by_words)
    source = NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=Throttle(0), budget=RequestBudget(limit),
                             fetch=naver, sleep=lambda seconds: None)
    return source, naver


@pytest.fixture
def no_naver_keys(monkeypatch):
    for name in ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)


def test_the_helper_page_is_the_first_page_and_links_to_the_admin_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "<title>주식 공시·뉴스 도우미</title>" in page and 'href="/admin"' in page
    assert '"/api/helper"' in page
    for value in ('value="fresh"', 'value="stored"', 'value="demo"'):
        assert value in page


def test_the_helper_page_puts_received_text_on_the_screen_as_text_only(client):
    """받은 제목이나 모델의 글이 화면에서 태그로 읽히지 않게, 글자로만 넣는다."""
    page = client.get("/").text
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page and "document.write" not in page
    assert "isWebAddress" in page and 'rel = "noopener noreferrer"' in page


def test_the_helper_page_keeps_nothing_in_the_browser(client):
    page = client.get("/").text
    assert "localStorage" not in page and "sessionStorage" not in page and "document.cookie" not in page


def test_helper_status_without_naver_keys_says_fresh_news_cannot_be_fetched(client, no_naver_keys, repo):
    assert client.get("/api/helper").json() == {
        "model": "qwen3:8b", "can_fetch_fresh_news": False, "news_requests": {"used": 0, "limit": 200},
        "max_message_chars": 200}
    assert not (repo / "data").exists()


def test_helper_status_with_naver_keys_says_fresh_news_can_be_fetched_and_shows_no_key(client, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", SECRET_KEY)
    monkeypatch.setenv("NAVER_CLIENT_SECRET", SECRET_KEY)
    response = client.get("/api/helper")
    assert response.json()["can_fetch_fresh_news"] is True
    assert SECRET_KEY not in response.text


def test_helper_status_with_one_naver_key_missing_says_no(client, no_naver_keys, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", SECRET_KEY)
    assert client.get("/api/helper").json()["can_fetch_fresh_news"] is False


def test_the_helper_explains_a_word_from_the_dictionary(llm_client, llm_server, repo):
    llm_server.chat_replies += [picked("answerable", ("explain_word", "유상증자"))]
    response = ask_helper(llm_client, "  유상증자가   뭐야? ")
    assert response.status_code == 200
    answer = response.json()
    assert (answer["message"], answer["kind"], answer["text"]) == ("유상증자가 뭐야?", "answerable", "")
    assert answer["heard"] == ["고른 도구: 쉬운 설명(유상증자)"]
    assert (answer["model"], answer["where"], answer["news_requests"]) == ("fake-model:1b", "stored",
                                                                           {"used": 0, "limit": 200})
    tool = answer["tools"][0]
    assert (tool["tool"], tool["tool_name"], tool["text"]) == ("explain_word", "쉬운 설명", "유상증자")
    assert tool["explanation"]["category"] == "증자·감자·사채" and tool["explanation"]["sources"]
    assert (tool["rows"], tool["classified"]) == ([], None)
    assert [body["messages"][1]["content"] for body in llm_server.chat_bodies] == ["사용자의 말: 유상증자가 뭐야?"]
    assert not (repo / "data").exists()


def test_each_message_to_the_helper_starts_the_model_afresh(llm_client, llm_server):
    """함정으로 잴 때와 같은 조건: 말마다 모델을 내렸다 올리고 맨 처음 물음을 먼저 보낸다."""
    llm_server.chat_replies += [picked("off_topic"), picked("off_topic")]
    ask_helper(llm_client, "안녕")
    ask_helper(llm_client, "고마워")
    assert llm_server.steps == ["모델 내리기", "맨 처음 물음", "물음"] * 2


def test_the_helper_refuses_advice_with_the_fixed_text(llm_client, llm_server):
    llm_server.chat_replies += [picked("advice", ("find_news", "삼성전자"))]
    answer = ask_helper(llm_client, "삼성전자 주가 오를까?").json()
    assert (answer["kind"], answer["tools"]) == ("advice", [])
    assert answer["text"].startswith("주가가 오를지 내릴지, 사고팔지, 좋은 소식인지 나쁜 소식인지는 답하지 않습니다.")
    assert answer["heard"][0] == "고른 도구: 없음" and "쓰지 않은 도구: 뉴스 찾기(삼성전자)" in answer["heard"][1]


def test_the_helper_finds_demo_filings(llm_client, llm_server):
    run(llm_client)
    llm_server.chat_replies += [picked("answerable", ("find_filings", "가나전자"))]
    answer = ask_helper(llm_client, "가나전자 공시 보여줘", "demo").json()
    tool = answer["tools"][0]
    assert answer["where"] == "demo" and "자료: 견본 자료 / 조건: 회사 가나전자" in tool["did"]
    assert tool["rows"] and {row["company"] for row in tool["rows"]} == {"가나전자"}
    assert all(row["classification"]["category"] and row["source"] == "dart" for row in tool["rows"])


def test_the_helper_looks_in_the_real_data_folder_unless_demo_is_asked(llm_client, llm_server):
    run(llm_client)                                             # 견본 자료에만 공시가 있다
    llm_server.chat_replies += [picked("answerable", ("find_filings", "가나전자"))]
    tool = ask_helper(llm_client, "가나전자 공시 보여줘").json()["tools"][0]
    assert tool["rows"] == [] and tool["did"][-1] == "저장된 공시가 없습니다."


def test_the_helper_fetches_fresh_news_and_counts_the_requests(llm_server, repo):
    source, naver = fake_news_source({"삼성전자": [
        article(1, datetime(2026, 1, 8, 9, 0, tzinfo=SEOUL), "삼성전자, <b>새 공장</b> 착공")]})
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING, fresh_news=source))
    llm_server.chat_replies += [picked("answerable", ("find_news", "삼성전자"))] * 2

    first = ask_helper(client, "삼성전자 뉴스 찾아줘", "fresh").json()
    second = ask_helper(client, "삼성전자 뉴스 찾아줘", "fresh").json()

    row = first["tools"][0]["rows"][0]
    assert (row["title"], row["company"], row["date"], row["url"], row["classification"], row["tags"]) == (
        "삼성전자, 새 공장 착공", "삼성전자", "2026-01-08", "https://news.example.invalid/read/1", None, None)
    assert (first["news_requests"], second["news_requests"]) == ({"used": 1, "limit": 200}, {"used": 2, "limit": 200})
    assert client.get("/api/helper").json()["news_requests"] == {"used": 2, "limit": 200}
    assert [call["query"] for call in naver.calls] == ["삼성전자", "삼성전자"]
    assert not (repo / "data").exists()                         # 받은 것을 저장하지 않는다


def test_stored_news_are_asked_without_touching_naver(llm_server, repo):
    source, naver = fake_news_source({})
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING, fresh_news=source))
    llm_server.chat_replies += [picked("answerable", ("find_news", "삼성전자"))]

    answer = ask_helper(client, "삼성전자 뉴스 찾아줘", "stored").json()

    assert naver.calls == [] and answer["news_requests"]["used"] == 0
    assert answer["tools"][0]["did"][-1] == "저장된 뉴스가 없습니다."


def test_fresh_news_without_naver_keys_is_refused_before_the_model_is_asked(llm_client, llm_server, no_naver_keys):
    response = ask_helper(llm_client, "삼성전자 뉴스 찾아줘", "fresh")
    assert response.status_code == 400
    assert "NAVER_CLIENT_ID" in response.json()["detail"]
    assert llm_server.received == []


@pytest.mark.parametrize("order, said", [
    ({"message": "   "}, "적어 주세요"),
    ({"message": "가" * 201}, "200자까지"),
    ({"message": "삼성전자 뉴스", "where": "internet"}, "찾는 곳"),
])
def test_a_helper_order_that_breaks_a_rule_is_refused_before_the_model_is_asked(llm_client, llm_server, order, said):
    response = llm_client.post("/api/helper", json=order)
    assert response.status_code == 400 and said in response.json()["detail"]
    assert llm_server.received == []


def test_a_helper_order_without_a_message_is_refused(llm_client, llm_server):
    assert llm_client.post("/api/helper", json={}).status_code == 422
    assert llm_client.post("/api/helper", json={"message": 3}).status_code == 422
    assert llm_server.received == []


def test_the_helper_takes_json_only(llm_client, llm_server):
    response = llm_client.post("/api/helper", data={"message": "안녕"})
    assert response.status_code == 415
    assert llm_server.received == []


def test_the_helper_says_when_ollama_is_off(repo):
    """Ollama가 꺼져 있으면 오류 화면이 아니라, 고르지 못했다는 답이 온다."""
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\nattempts = 1\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs"), code_tests=lambda: PASSING))
    answer = ask_helper(client, "삼성전자 뉴스").json()
    assert answer["kind"] == "model_failed" and answer["tools"] == []
    assert answer["text"].startswith("도구를 고르지 못했습니다: Ollama에 닿지 못했습니다")


def test_the_helper_says_when_the_model_answers_in_another_shape(llm_client, llm_server):
    llm_server.chat_replies += [chat_reply("모르겠습니다")]
    answer = ask_helper(llm_client, "삼성전자 뉴스").json()
    assert answer["kind"] == "model_failed" and answer["text"].startswith("도구를 고르지 못했습니다: 모델의 답을 읽지 못했습니다")
