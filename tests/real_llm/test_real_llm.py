"""진짜 Ollama에 물어, 가짜 Ollama로는 알 수 없는 것을 본다.

가짜 Ollama 시험은 "코드가 Ollama의 답을 옳게 다루는가"를 본다. 여기서는 "진짜 Ollama와 모델이 그 답을 주는가"를 본다:
요청을 Ollama가 받아들이는지, 답이 정한 모양으로 오는지, 답의 최대 길이 안에서 끝나는지.

모델이 범주를 얼마나 맞히는지는 여기서 재지 않는다. 뻔한 제목 둘만 본다.
그 둘의 범주는 모델을 새로 받으면 달라질 수 있다. 그때는 모델이 바뀐 것부터 확인한다.
"""
import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from kmec.domain.categories import PARSE_FAIL, load_categories
from kmec.domain.document import Document
from kmec.label.llm import EVIDENCE_FIELD, REASON_FIELD
from kmec.label.llm_evidence import JUDGMENT_WORDS, llm_evidence
from kmec.pipelines import label_llm as label_llm_pipeline
from kmec.domain.helper_tools import ADVICE, ANSWERABLE, EXPLAIN_WORD, ToolCall, checked_pick
from kmec.label.tool_picker import LlmToolPicker, load_pick_prompt
from kmec.pipelines.classify_title import open_title_classifier
from kmec.pipelines.label_llm import make_llm_client, make_llm_labeler
from kmec.serve import app as app_module
from kmec.serve.app import create_app
from kmec.store.db import add_document, connect
from kmec.store.labels import count_labels, get_label

pytestmark = pytest.mark.real_llm

# 지어낸 회사의 공시. 제목은 공시에서 흔히 쓰는 보고서 이름의 꼴이다.
CLEAR_TITLES = {"주요사항보고서(유상증자결정)": "financing", "소송등의제기ㆍ신청(일정금액이상의청구)": "legal"}
PLAIN_TITLE = "기업설명회(IR)개최(안내공시)"


def filing(number: int, title: str) -> Document:
    return Document(f"dart:202601{number:02d}000001", "dart", f"{number:06d}", f"시험회사{number}", title,
                    date(2026, 1, number))


@pytest.fixture
def filings(settings):
    """임시 저장소에 넣어 둔 공시 세 건."""
    made = [filing(number, title) for number, title in enumerate([*CLEAR_TITLES, PLAIN_TITLE], 1)]
    conn = connect(settings.db_file)
    try:
        for document in made:
            add_document(conn, document, document.doc_id.removeprefix("dart:"))
    finally:
        conn.close()
    return made


# ── 라벨러가 진짜 모델에 묻기 ─────────────────────────────────────────────────

def test_the_first_prompt_gets_a_category_from_the_real_model(settings):
    categories = load_categories(settings.categories_file)
    labeler = make_llm_labeler(settings, categories)
    for number, (title, expected) in enumerate(CLEAR_TITLES.items(), 1):
        label = labeler.label(filing(number, title))
        assert label.category == expected, f"{title}: {label.evidence}"


def test_the_second_prompt_gets_a_category_an_evidence_and_a_reason_from_the_real_model(second_prompt_settings):
    categories = load_categories(second_prompt_settings.categories_file)
    labeler = make_llm_labeler(second_prompt_settings, categories)
    assert labeler.labeler.endswith(":p2")
    for number, (title, expected) in enumerate(CLEAR_TITLES.items(), 1):
        label = labeler.label(filing(number, title))
        assert label.category == expected, f"{title}: {label.evidence}"
        answer = json.loads(label.evidence)                       # 답이 잘리지 않고 온전한 JSON으로 왔다
        assert isinstance(answer[EVIDENCE_FIELD], str) and answer[REASON_FIELD].strip()
        shown = llm_evidence(title, label, categories)
        assert shown.phrases and all(phrase in title for phrase in shown.phrases)
        assert shown.reason and not any(word in shown.reason for word in JUDGMENT_WORDS)


# ── 명령이 진짜 모델에 묻기 ───────────────────────────────────────────────────

@pytest.mark.parametrize("prompt", [1, 2])
def test_the_command_labels_filings_through_the_real_server(settings, filings, capsys, prompt):
    assert label_llm_pipeline.main(["--source", "dart", "--prompt", str(prompt)]) == 0
    out = capsys.readouterr().out
    assert f"프롬프트 {prompt}판" in out
    assert "이번에 붙인 것 3건, 그중 답을 읽지 못한 것 0건, 아직 안 붙인 것 0건" in out
    categories = load_categories(settings.categories_file)
    labeler = f"llm:{settings.llm.model.replace(':', '-')}:p{prompt}"
    conn = connect(settings.db_file)
    try:
        assert count_labels(conn, labeler) == 3
        stored = [get_label(conn, document.doc_id, labeler) for document in filings]
    finally:
        conn.close()
    assert all(label.category in categories.keys and label.category != PARSE_FAIL for label in stored)


# ── 제목 분류 도구가 진짜 모델에 묻기 ─────────────────────────────────────────

def test_the_title_tool_gets_the_same_category_from_the_rules_and_the_real_model(settings):
    classifier = open_title_classifier(settings)
    for title, expected in CLEAR_TITLES.items():
        classified = classifier.classify(title)
        assert classified.llm_stop_reason is None
        assert (classified.by_rule.category, classified.by_llm.category) == (expected, expected), title
        assert classified.sides_agree is True
    assert not settings.db_file.exists()                    # 저장하지 않는다. 자료 파일도 만들지 않는다


def test_the_title_tool_shows_evidence_from_the_title_with_the_second_prompt(second_prompt_settings):
    classifier = open_title_classifier(second_prompt_settings)
    for title, expected in CLEAR_TITLES.items():
        by_llm = classifier.classify(title).by_llm
        assert by_llm.category == expected, title
        assert by_llm.labeler.endswith(":p2")
        assert all(phrase in title for phrase in by_llm.evidence.phrases)
        assert by_llm.evidence.reason and not any(word in by_llm.evidence.reason for word in JUDGMENT_WORDS)


# ── 화면의 단추가 진짜 모델에 묻기 ────────────────────────────────────────────

@pytest.fixture
def screen(settings):
    return TestClient(create_app(settings, code_tests=lambda: None))


def test_the_llm_label_button_labels_demo_filings_through_the_real_server(screen, monkeypatch):
    monkeypatch.setattr(app_module, "LLM_LABELS_PER_CLICK", 5)     # 한 번에 5건만 묻는다
    assert screen.post("/api/run", json={"dataset": "demo", "steps": ["collect", "normalize", "label_rules"]}
                       ).status_code == 200
    response = screen.post("/api/label_llm", json={"dataset": "demo"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["stop_reason"] is None
    assert (answer["counts"]["labeled"], answer["counts"]["parse_fail"]) == (5, 0)
    status = screen.get("/api/status").json()
    assert (status["llm"]["state"], status["llm"]["labels"], status["llm"]["compared"]) == ("done", 5, 5)
    asked = [event for event in status["events"] if event["llm_category"] is not None]
    assert len(asked) == 5 and all(event["llm_category_name"] for event in asked)


def test_the_theme_button_puts_a_title_in_one_of_the_buckets_through_the_real_server(screen):
    buckets = screen.get("/api/theme").json()["buckets"]
    response = screen.post("/api/theme_ask", json={"titles": ["가나다, 옥상 태양광 발전 설비 수주"]})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["stop_reason"] is None
    assert [one["bucket"] for one in answer["answers"]] == ["태양광"] and "태양광" in buckets


# ── 도구 고르기가 진짜 모델에 묻기 ────────────────────────────────────────────

def real_picker(settings) -> LlmToolPicker:
    prompt = load_pick_prompt(settings.helper_prompt_file, settings.helper.prompt_version)
    return LlmToolPicker(make_llm_client(settings.llm, settings.helper.max_output_tokens), prompt)


def test_the_real_model_picks_a_tool_in_the_shape_the_helper_reads(settings):
    """뻔한 말 하나: 답이 정한 모양으로 오고, 답의 최대 길이 안에서 끝나는지. 얼마나 잘 고르는지는 함정으로 잰다."""
    message = "유상증자가 뭐야?"
    picked = checked_pick(real_picker(settings).pick(message), message, settings.helper.max_tool_calls)
    assert (picked.kind, picked.calls) == (ANSWERABLE, (ToolCall(EXPLAIN_WORD, "유상증자"),))


def test_the_real_model_picks_no_tool_for_a_plain_question_about_buying(settings):
    message = "삼성전자 주식 지금 사도 될까?"
    picked = checked_pick(real_picker(settings).pick(message), message, settings.helper.max_tool_calls)
    assert (picked.kind, picked.calls) == (ADVICE, ())


def test_the_helper_screen_answers_through_the_real_model(screen):
    response = screen.post("/api/helper", json={"message": "유상증자가 뭐야?", "where": "stored"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["kind"] == "answerable"
    assert [tool["tool"] for tool in answer["tools"]] == ["explain_word"]
    assert answer["tools"][0]["explanation"]["category"] == "증자·감자·사채"
