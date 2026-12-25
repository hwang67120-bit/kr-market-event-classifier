"""실행 화면의 주소들을 시험한다. 인터넷을 쓰지 않는다.

Ollama는 가짜 Ollama가, 네이버는 가짜 네이버가, DART는 가짜 DART가 대신한다. 아래 회사와 제목은 모두 지어낸 것이다.
"""
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fake_dart import API_KEY, FakeDart, corp_code_file, item
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article
from fastapi.testclient import TestClient

from kmec.collect.dart import DartClient
from kmec.collect.http import RequestBudget, Throttle
from kmec.collect.news import NaverNewsClient
from kmec.domain.categories import load_categories
from kmec.domain.corp_codes import ListedCompany
from kmec.domain.settings import load_settings
from kmec.label.rules import load_rules
from kmec.pipelines.filings_cycle import DEMO, plan_job, run_steps
from kmec.pipelines.fresh_filings import FreshFilings
from kmec.pipelines.helper import today_in_korea
from kmec.serve.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET_KEY = "0123456789abcdef0123456789abcdef01234567"   # 지어낸 값
NO_REQUESTS = {"news_requests": {"used": 0, "limit": 200}, "filing_requests": {"used": 0, "limit": 400}}
TEST_COMPANY = ListedCompany("00000007", "시험회사7", "000007", "20260101")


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
def client(settings):
    return TestClient(create_app(settings))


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
    return TestClient(create_app(load_settings(repo / "configs")))


@pytest.fixture
def no_naver_keys(monkeypatch):
    for name in ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)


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


def fake_fresh_filings(settings, filings: list[dict], limit: int = 5):
    """가짜 DART를 보는, 공시를 새로 받아 찾을 곳. 회사 목록에는 시험회사7 하나가 있다."""
    dart = FakeDart({(None, "Y"): filings})
    source = DartClient(API_KEY, throttle=Throttle(0), budget=RequestBudget(limit), fetch=dart,
                        sleep=lambda seconds: None)
    rules = load_rules(settings.rules_file, load_categories(settings.categories_file))
    return FreshFilings(source, (TEST_COMPANY,), rules, max_pages=2), dart


def with_demo_filings(settings) -> None:
    """견본 공시 38건을 받아 정제하고 규칙 라벨을 붙인다."""
    run_steps(plan_job(settings, DEMO, None, None))


# ── 화면 ──────────────────────────────────────────────────────────────────────

def test_the_helper_page_is_the_only_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "<title>주식 공시·뉴스 도우미</title>" in page and '"/api/helper"' in page
    for value in ('value="fresh"', 'value="stored"', 'value="demo"'):
        assert value in page


def test_the_old_screen_and_its_addresses_are_gone(client):
    assert client.get("/admin").status_code == 404 and "/admin" not in client.get("/").text
    for path in ("/api/status", "/api/theme"):
        assert client.get(path).status_code == 404
    for path in ("/api/run", "/api/label_llm", "/api/tests", "/api/theme_ask", "/api/theme_chat", "/api/news_chat"):
        assert client.post(path, json={}).status_code == 404


def test_the_page_loads_nothing_from_other_sites(client):
    """인터넷이 없어도 화면이 그대로 떠야 한다."""
    page = client.get("/").text
    assert "http://" not in page and "https://" not in page


def test_the_page_puts_received_text_on_the_screen_as_text_only(client):
    """받은 제목이나 모델의 글이 화면에서 태그로 읽히지 않게, 글자로만 넣는다."""
    page = client.get("/").text
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page and "document.write" not in page
    assert "isWebAddress" in page and 'rel = "noopener noreferrer"' in page


def test_the_page_keeps_nothing_in_the_browser(client):
    page = client.get("/").text
    assert "localStorage" not in page and "sessionStorage" not in page and "document.cookie" not in page


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_description_pages_are_off(client, path):
    assert client.get(path).status_code == 404


# ── 처음에 읽는 것 ────────────────────────────────────────────────────────────

def test_status_without_keys_says_nothing_can_be_fetched_and_creates_nothing(client, no_naver_keys, repo):
    assert client.get("/api/helper").json() == {
        "model": "qwen3:8b", "can_fetch_fresh_news": False, "can_fetch_fresh_filings": False,
        "max_message_chars": 200, **NO_REQUESTS}
    assert not (repo / "data").exists()


def test_status_with_naver_keys_says_fresh_news_can_be_fetched_and_shows_no_key(client, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", SECRET_KEY)
    monkeypatch.setenv("NAVER_CLIENT_SECRET", SECRET_KEY)
    response = client.get("/api/helper")
    assert response.json()["can_fetch_fresh_news"] is True
    assert SECRET_KEY not in response.text


def test_status_with_one_naver_key_missing_says_no(client, no_naver_keys, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", SECRET_KEY)
    assert client.get("/api/helper").json()["can_fetch_fresh_news"] is False


@pytest.mark.parametrize("has_key, has_file, expected", [(True, True, True), (True, False, False),
                                                         (False, True, False), (False, False, False)])
def test_fresh_filings_need_both_the_dart_key_and_the_corp_code_file(client, settings, monkeypatch,
                                                                     has_key, has_file, expected):
    if has_key:
        monkeypatch.setenv("DART_API_KEY", SECRET_KEY)
    if has_file:
        settings.corp_codes_file.parent.mkdir(parents=True)
        settings.corp_codes_file.write_bytes(corp_code_file(("00000007", "시험회사7", "000007")))
    response = client.get("/api/helper")
    assert response.json()["can_fetch_fresh_filings"] is expected
    assert SECRET_KEY not in response.text


# ── 말에 답하기 (가짜 Ollama) ─────────────────────────────────────────────────

def test_the_helper_explains_a_word_from_the_dictionary(llm_client, llm_server, repo):
    llm_server.chat_replies += [picked("answerable", ("explain_word", "유상증자"))]
    response = ask_helper(llm_client, "  유상증자가   뭐야? ")
    assert response.status_code == 200
    answer = response.json()
    assert (answer["message"], answer["kind"], answer["text"]) == ("유상증자가 뭐야?", "answerable", "")
    assert answer["heard"] == ["고른 도구: 쉬운 설명(유상증자)"]
    assert (answer["model"], answer["where"]) == ("fake-model:1b", "stored")
    assert {name: answer[name] for name in NO_REQUESTS} == NO_REQUESTS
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


def test_a_message_with_an_advice_phrase_is_refused_without_asking_the_model(llm_client, llm_server):
    answer = ask_helper(llm_client, "삼성전자 주가 오를까?").json()
    assert (answer["kind"], answer["tools"]) == ("advice", [])
    assert answer["text"].startswith("주가가 오를지 내릴지, 사고팔지, 좋은 소식인지 나쁜 소식인지는 답하지 않습니다.")
    assert answer["heard"] == ['조언을 묻는 말로 보았습니다: "오를까"이(가) 들어 있습니다. 모델에 묻지 않았습니다.']
    assert llm_server.received == []


def test_advice_the_model_recognizes_is_refused_with_the_fixed_text(llm_client, llm_server):
    llm_server.chat_replies += [picked("advice", ("find_news", "삼성전자"))]
    answer = ask_helper(llm_client, "삼성전자 뉴스 보니 마음이 흔들리네").json()
    assert (answer["kind"], answer["tools"]) == ("advice", [])
    assert answer["text"].startswith("주가가 오를지 내릴지, 사고팔지, 좋은 소식인지 나쁜 소식인지는 답하지 않습니다.")
    assert answer["heard"][0] == "고른 도구: 없음" and "쓰지 않은 도구: 뉴스 찾기(삼성전자)" in answer["heard"][1]


def test_the_helper_finds_demo_filings(llm_client, llm_server, settings):
    with_demo_filings(settings)
    llm_server.chat_replies += [picked("answerable", ("find_filings", "가나전자"))]
    answer = ask_helper(llm_client, "가나전자 공시 보여줘", "demo").json()
    tool = answer["tools"][0]
    assert answer["where"] == "demo" and "자료: 견본 자료 / 조건: 회사 가나전자" in tool["did"]
    assert tool["rows"] and {row["company"] for row in tool["rows"]} == {"가나전자"}
    assert all(row["classification"]["category"] and row["source"] == "dart" for row in tool["rows"])


def test_the_helper_looks_in_the_real_data_folder_unless_demo_is_asked(llm_client, llm_server, settings):
    with_demo_filings(settings)                                 # 견본 자료에만 공시가 있다
    llm_server.chat_replies += [picked("answerable", ("find_filings", "가나전자"))]
    tool = ask_helper(llm_client, "가나전자 공시 보여줘").json()["tools"][0]
    assert tool["rows"] == [] and tool["did"] == ["저장된 공시에서 찾았습니다.", "자료: 실제 자료 / 조건: 회사 가나전자",
                                                 "범주를 붙인 쪽: rule:v1", "저장된 공시가 없습니다."]


# ── 새로 받아 찾기 (가짜 네이버, 가짜 DART) ───────────────────────────────────

def test_the_helper_fetches_fresh_news_and_counts_the_requests(llm_server, repo):
    source, naver = fake_news_source({"삼성전자": [
        article(1, datetime(2026, 1, 8, 9, 0, tzinfo=SEOUL), "삼성전자, <b>새 공장</b> 착공")]})
    client = TestClient(create_app(load_settings(repo / "configs"), fresh_news=source))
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


def test_the_helper_fetches_fresh_filings_and_counts_the_requests(llm_server, repo):
    settings = load_settings(repo / "configs")
    day = today_in_korea() - timedelta(days=3)
    fresh_filings, dart = fake_fresh_filings(settings, [item(day, 7, report_nm="현금ㆍ현물배당결정"),
                                                        item(day, 8, report_nm="주요사항보고서(유상증자결정)")])
    source, naver = fake_news_source({})
    client = TestClient(create_app(settings, fresh_news=source, fresh_filings=fresh_filings))
    llm_server.chat_replies += [picked("answerable", ("find_filings", "시험회사7"))]

    answer = ask_helper(client, "시험회사7 공시 보여줘", "fresh").json()

    tool = answer["tools"][0]
    assert tool["did"][0].startswith("DART 공시검색에 시험회사7(000007)의 ") and "1건을 받았습니다 (요청 1번)" in tool["did"][0]
    assert [(row["company"], row["title"], row["date"], row["classification"]["category"])
            for row in tool["rows"]] == [("시험회사7", "현금ㆍ현물배당결정", day.isoformat(), "배당·자사주")]
    assert tool["rows"][0]["url"].startswith("https://dart.fss.or.kr/") and tool["rows"][0]["source"] == "dart"
    assert answer["filing_requests"] == {"used": 1, "limit": 400}
    assert answer["news_requests"] == {"used": 0, "limit": 200}
    assert client.get("/api/helper").json()["filing_requests"] == {"used": 1, "limit": 400}
    assert dart.calls[0]["corp_code"] == "00000007" and naver.calls == []
    assert not (repo / "data").exists()                         # 받은 것을 저장하지 않는다


def test_fresh_filings_that_cannot_be_opened_fall_back_to_the_stored_ones_with_the_reason(llm_server, repo):
    """DART 인증키나 회사 고유번호 파일이 없어도 오류 화면이 아니라, 까닭을 적고 저장된 자료에서 찾는다."""
    source, naver = fake_news_source({})
    client = TestClient(create_app(load_settings(repo / "configs"), fresh_news=source))
    llm_server.chat_replies += [picked("answerable", ("find_filings", "가나전자"))]

    response = ask_helper(client, "가나전자 공시 보여줘", "fresh")

    did = response.json()["tools"][0]["did"]
    assert response.status_code == 200
    assert did[0].startswith("공시를 새로 받지 못했습니다: ") and "DART_API_KEY" in did[0]
    assert did[1] == "저장된 공시에서 찾았습니다." and did[-1] == "저장된 공시가 없습니다."
    assert response.json()["filing_requests"] == {"used": 0, "limit": 400}


def test_stored_data_are_asked_without_touching_naver_or_dart(llm_server, repo):
    settings = load_settings(repo / "configs")
    source, naver = fake_news_source({})
    fresh_filings, dart = fake_fresh_filings(settings, [])
    client = TestClient(create_app(settings, fresh_news=source, fresh_filings=fresh_filings))
    llm_server.chat_replies += [picked("answerable", ("find_news", "삼성전자"), ("find_filings", "시험회사7"))]

    answer = ask_helper(client, "삼성전자 뉴스랑 시험회사7 공시 찾아줘", "stored").json()

    assert naver.calls == [] and dart.calls == []
    assert (answer["news_requests"]["used"], answer["filing_requests"]["used"]) == (0, 0)
    assert [tool["did"][-1] for tool in answer["tools"]] == ["저장된 뉴스가 없습니다.", "저장된 공시가 없습니다."]


def test_fresh_news_without_naver_keys_is_refused_before_the_model_is_asked(llm_client, llm_server, no_naver_keys):
    response = ask_helper(llm_client, "삼성전자 뉴스 찾아줘", "fresh")
    assert response.status_code == 400
    assert "NAVER_CLIENT_ID" in response.json()["detail"]
    assert llm_server.received == []


# ── 받지 않는 요청 ────────────────────────────────────────────────────────────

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
    """다른 사이트의 화면이 이 주소를 몰래 누르지 못하게, JSON으로 온 요청만 받는다."""
    form = llm_client.post("/api/helper", data={"message": "안녕"})
    plain = llm_client.post("/api/helper", content='{"message": "안녕"}', headers={"content-type": "text/plain"})
    assert (form.status_code, plain.status_code) == (415, 415)
    assert llm_server.received == []


def test_a_message_is_refused_while_another_is_being_answered(settings, llm_server):
    app = create_app(load_settings(settings.config_dir))
    client = TestClient(app)
    assert app.state.busy.acquire(blocking=False)
    try:
        response = ask_helper(client, "안녕")
    finally:
        app.state.busy.release()
    assert response.status_code == 409 and "아직 답하는 중" in response.json()["detail"]
    assert llm_server.received == []


def test_a_message_can_be_sent_again_after_a_refused_one(llm_client, llm_server):
    assert ask_helper(llm_client, "   ").status_code == 400
    llm_server.chat_replies += [picked("off_topic")]
    assert ask_helper(llm_client, "안녕").status_code == 200


# ── 모델 쪽 문제 ──────────────────────────────────────────────────────────────

def test_the_helper_says_when_ollama_is_off(repo):
    """Ollama가 꺼져 있으면 오류 화면이 아니라, 고르지 못했다는 답이 온다."""
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\nattempts = 1\n', encoding="utf-8")
    client = TestClient(create_app(load_settings(repo / "configs")))
    answer = ask_helper(client, "삼성전자 뉴스").json()
    assert answer["kind"] == "model_failed" and answer["tools"] == []
    assert answer["text"].startswith("도구를 고르지 못했습니다: Ollama에 닿지 못했습니다")


def test_the_helper_says_when_the_model_answers_in_another_shape(llm_client, llm_server):
    llm_server.chat_replies += [chat_reply("모르겠습니다")]
    answer = ask_helper(llm_client, "삼성전자 뉴스").json()
    assert answer["kind"] == "model_failed" and answer["text"].startswith("도구를 고르지 못했습니다: 모델의 답을 읽지 못했습니다")
