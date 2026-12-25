import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, error_reply, unused_local_url

from kmec.domain.categories import PARSE_FAIL, load_categories
from kmec.domain.document import Document, news_doc_id
from kmec.domain.label import Label
from kmec.domain.settings import load_settings
from kmec.label.llm import LlmLabeler, load_prompt
from kmec.label.llm_evidence import llm_evidence
from kmec.label.ollama_client import FixedStartClient, LlmRequestRejected, LlmUnavailable, OllamaClient
from kmec.pipelines import label_llm as label_llm_pipeline
from kmec.pipelines.filings_cycle import DEMO, plan_job, run_steps
from kmec.pipelines.label_llm import (
    RUN_KIND,
    LlmStopped,
    ModelNotOnServer,
    answer_token_limit,
    label_documents_by_llm,
    make_llm_client,
    make_llm_labeler,
    run_llm_labeling,
)
from kmec.store.db import add_document, connect
from kmec.store.labels import add_label, count_labels, get_label
from kmec.store.runs import last_run

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)
LABELER = "llm:fake-model-1b:p1"

# 시험용으로 지어낸 공시 제목. 날짜가 빠른 것부터 적었다.
TITLES = ["유상증자 결정", "공급계약 체결", "소송 제기", "사업보고서", "대표이사 변경"]


def said(category: str) -> str:
    """모델이 그 범주를 골랐을 때의 답 원문."""
    return f'{{"category": "{category}"}}'


class FakeClient:
    """미리 넣어 둔 답을 차례로 돌려주는 가짜 LLM. 답 자리에 오류를 넣으면 그 오류를 낸다."""
    model = "fake-model:1b"

    def __init__(self, answers, digest="sha256:fake-digest"):
        self.answers = list(answers)
        self.digest = digest
        self.asked: list[str] = []

    def model_digest(self):
        return self.digest

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        self.asked.append(user)
        reply = self.answers.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓인다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def categories(settings):
    return load_categories(settings.categories_file)


@pytest.fixture
def conn(settings):
    connection = connect(settings.db_file)
    yield connection
    connection.close()


@pytest.fixture
def filings(conn):
    made = []
    for number, title in enumerate(TITLES, 1):
        document = Document(f"dart:202601{number:02d}000001", "dart", f"{number:06d}", f"시험회사{number}",
                            title, date(2026, 1, number))
        add_document(conn, document, document.doc_id.removeprefix("dart:"))
        made.append(document)
    return made


class Waits:
    """기다린 시간을 적어 두는 가짜 sleep."""

    def __init__(self):
        self.seconds: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def run(settings, conn, categories, client, **options):
    prompt = load_prompt(settings.prompt_file, settings.llm.prompt_version)
    options.setdefault("sleep", Waits())
    options.setdefault("source", "dart")
    return label_documents_by_llm(settings, conn, categories, LlmLabeler(client, prompt, categories),
                                  now=lambda: NOW, **options)


# ── 붙이기 ────────────────────────────────────────────────────────────────────

def test_every_waiting_filing_gets_the_label_the_model_chose(settings, conn, categories, filings):
    chosen = ["financing", "contract", "legal", "other", "management"]
    client = FakeClient(said(category) for category in chosen)
    counts = run(settings, conn, categories, client)
    assert (counts["labeled"], counts["parse_fail"], counts["remaining"]) == (5, 0, 0)
    for document, category in zip(filings, chosen):
        assert get_label(conn, document.doc_id, LABELER) == Label(
            document.doc_id, LABELER, category, categories.version, evidence=said(category))
    assert counts["by_category"]["financing"] == 1 and counts["by_category"]["earnings"] == 0
    assert list(counts["by_category"]) == [*categories.keys, PARSE_FAIL]


def test_filings_are_asked_one_at_a_time_oldest_first(settings, conn, categories, filings):
    client = FakeClient([said("other")] * 5)
    run(settings, conn, categories, client)
    assert client.asked == [f"제목: {title}" for title in TITLES]


def test_a_second_run_asks_nothing(settings, conn, categories, filings):
    run(settings, conn, categories, FakeClient([said("other")] * 5))
    again = FakeClient([])
    counts = run(settings, conn, categories, again)
    assert again.asked == [] and (counts["labeled"], counts["remaining"]) == (0, 0)
    assert count_labels(conn, LABELER) == 5


def test_limit_labels_only_that_many_and_reports_the_rest(settings, conn, categories, filings):
    client = FakeClient([said("other")] * 2)
    counts = run(settings, conn, categories, client, limit=2)
    assert client.asked == ["제목: 유상증자 결정", "제목: 공급계약 체결"]
    assert (counts["labeled"], counts["remaining"]) == (2, 3)
    rest = FakeClient([said("other")] * 3)
    assert run(settings, conn, categories, rest)["labeled"] == 3     # 이어서 하면 남은 것부터
    assert rest.asked == ["제목: 소송 제기", "제목: 사업보고서", "제목: 대표이사 변경"]


def test_only_the_asked_source_is_labeled(settings, conn, categories, filings):
    news = Document(news_doc_id("000001", "https://example.invalid/1"), "news", "000001", "시험회사1",
                    "뉴스 제목", date(2026, 1, 1))
    add_document(conn, news, "https://example.invalid/1")
    client = FakeClient([said("other")] * 5)
    run(settings, conn, categories, client)
    assert "제목: 뉴스 제목" not in client.asked and get_label(conn, news.doc_id, LABELER) is None


def test_news_is_labeled_when_news_is_asked_for(settings, conn, categories, filings):
    news = Document(news_doc_id("000001", "https://example.invalid/1"), "news", "000001", "시험회사1",
                    "뉴스 제목", date(2026, 1, 1))
    add_document(conn, news, "https://example.invalid/1")
    client = FakeClient([said("legal")])
    counts = run(settings, conn, categories, client, source="news")
    assert client.asked == ["제목: 뉴스 제목"]
    assert (counts["labeled"], counts["remaining"]) == (1, 0) and count_labels(conn, LABELER) == 1
    assert last_run(conn, RUN_KIND)["config"]["source"] == "news"


def test_an_answer_outside_the_categories_is_kept_as_parse_fail(settings, conn, categories, filings):
    client = FakeClient([said("weather"), "잘 모르겠습니다", said("other"), said("other"), said("other")])
    counts = run(settings, conn, categories, client)
    assert (counts["labeled"], counts["parse_fail"]) == (5, 2)
    assert counts["by_category"][PARSE_FAIL] == 2 and counts["by_category"]["other"] == 3
    first = get_label(conn, filings[0].doc_id, LABELER)
    assert (first.category, first.evidence) == (PARSE_FAIL, said("weather"))
    assert get_label(conn, filings[1].doc_id, LABELER).evidence == "잘 모르겠습니다"


def test_rule_labels_on_the_same_filings_are_left_alone(settings, conn, categories, filings):
    for document in filings:
        add_label(conn, Label(document.doc_id, "rule:v1", "other", categories.version), NOW)
    counts = run(settings, conn, categories, FakeClient([said("legal")] * 5))
    assert counts["labeled"] == 5
    assert count_labels(conn, "rule:v1") == 5 and count_labels(conn, LABELER) == 5
    assert get_label(conn, filings[0].doc_id, "rule:v1").category == "other"


def test_no_filings_is_fine(settings, conn, categories):
    counts = run(settings, conn, categories, FakeClient([]))
    assert (counts["labeled"], counts["remaining"]) == (0, 0)


# ── Ollama에 닿지 못할 때 ───────────────────────────────────────────────────────

def test_an_unreachable_server_is_asked_again_after_a_wait(settings, conn, categories, filings):
    client = FakeClient([LlmUnavailable("꺼짐"), LlmUnavailable("꺼짐"), *[said("other")] * 5])
    waits = Waits()
    counts = run(settings, conn, categories, client, sleep=waits)
    assert counts["labeled"] == 5
    assert client.asked[:3] == ["제목: 유상증자 결정"] * 3        # 같은 제목을 다시 물었다
    assert waits.seconds == [settings.llm.retry_wait_seconds] * 2


def test_after_the_last_attempt_the_run_stops_and_keeps_what_it_labeled(settings, conn, categories, filings):
    attempts = settings.llm.attempts
    client = FakeClient([said("financing"), said("contract"), *[LlmUnavailable("꺼짐")] * attempts])
    waits = Waits()
    with pytest.raises(LlmStopped, match=f"{attempts}번 물었지만 답을 받지 못했습니다 \\(꺼짐\\)"):
        run(settings, conn, categories, client, sleep=waits)
    assert len(waits.seconds) == attempts - 1                  # 마지막 시도 뒤에는 기다리지 않는다
    assert count_labels(conn, LABELER) == 2
    assert get_label(conn, filings[1].doc_id, LABELER).category == "contract"
    stopped = last_run(conn, RUN_KIND)
    assert stopped["status"] == "failed" and stopped["error"].startswith("LlmStopped:")
    assert stopped["counts"]["labeled"] == 2


def test_a_run_after_a_stop_continues_with_what_is_left(settings, conn, categories, filings):
    broken = FakeClient([said("financing"), said("contract"), *[LlmUnavailable("꺼짐")] * settings.llm.attempts])
    with pytest.raises(LlmStopped):
        run(settings, conn, categories, broken)
    back = FakeClient([said("legal"), said("other"), said("management")])
    counts = run(settings, conn, categories, back)
    assert back.asked == ["제목: 소송 제기", "제목: 사업보고서", "제목: 대표이사 변경"]
    assert (counts["labeled"], counts["remaining"]) == (3, 0)
    assert count_labels(conn, LABELER) == 5


def test_a_rejected_request_is_not_asked_again(settings, conn, categories, filings):
    client = FakeClient([said("other"), LlmRequestRejected("없는 모델")])
    waits = Waits()
    with pytest.raises(LlmRequestRejected):
        run(settings, conn, categories, client, sleep=waits)
    assert len(client.asked) == 2 and waits.seconds == []
    assert count_labels(conn, LABELER) == 1


def test_a_model_the_server_does_not_have_stops_before_asking(settings, conn, categories, filings):
    client = FakeClient([said("other")] * 5, digest=None)
    with pytest.raises(ModelNotOnServer, match="fake-model:1b"):
        run(settings, conn, categories, client)
    assert client.asked == [] and count_labels(conn, LABELER) == 0
    assert last_run(conn, RUN_KIND)["status"] == "failed"      # 시작도 못 한 것도 기록에 남는다


# ── 실행 기록 ─────────────────────────────────────────────────────────────────

def test_the_run_records_the_conditions_and_the_time(settings, conn, categories, filings):
    ticks = iter(range(0, 1000, 2))                             # 부를 때마다 2초씩 흐르는 가짜 시계
    counts = run(settings, conn, categories, FakeClient([said("other")] * 3), limit=3,
                 timer=lambda: float(next(ticks)))
    done = last_run(conn, RUN_KIND)
    prompt = load_prompt(settings.prompt_file, settings.llm.prompt_version)
    assert done["status"] == "ok"
    assert done["config"] == {
        "source": "dart", "labeler": LABELER, "limit": 3, "model": settings.llm.model,
        "prompt_version": 1, "prompt_fingerprint": prompt.fingerprint,
        "category_version": categories.version, "num_ctx": settings.llm.num_ctx,
        "max_output_tokens": settings.llm.max_output_tokens,
    }
    assert done["counts"]["model_digest"] == "sha256:fake-digest"
    assert counts["seconds"] == 6.0 and done["counts"]["seconds"] == 6.0
    assert done["counts"]["labeled"] == 3 and done["counts"]["remaining"] == 2


def test_each_label_points_at_its_run(settings, conn, categories, filings):
    run(settings, conn, categories, FakeClient([said("other")] * 5))
    run_id = last_run(conn, RUN_KIND)["run_id"]
    rows = conn.execute("SELECT DISTINCT run_id FROM label WHERE labeler = ?", (LABELER,)).fetchall()
    assert [row[0] for row in rows] == [run_id]


# ── 설정대로 만들기 ───────────────────────────────────────────────────────────

def test_the_labeler_is_built_from_the_settings(repo, categories):
    (repo / "configs" / "local.toml").write_text(
        '[llm]\nbase_url = "http://192.168.0.7:11434"\nmodel = "some-model:8b"\nnum_ctx = 4096\n'
        "max_output_tokens = 32\ntimeout_seconds = 45\nkeep_alive_seconds = 0\n", encoding="utf-8")
    settings = load_settings(repo / "configs")
    labeler = make_llm_labeler(settings, categories)
    server = OllamaClient("http://192.168.0.7:11434", "some-model:8b", num_ctx=4096,
                          max_output_tokens=32, timeout_seconds=45, keep_alive_seconds=0)
    assert labeler.client == FixedStartClient(server, settings.llm.first_question)
    assert labeler.labeler == "llm:some-model-8b:p1"
    assert labeler.prompt == load_prompt(settings.prompt_file, 1)


# ── 명령으로 실행 (가짜 Ollama) ─────────────────────────────────────────────────

@pytest.fixture
def server(repo):
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\nretry_wait_seconds = 0\n',
        encoding="utf-8")
    yield fake
    fake.stop()


def test_main_labels_through_the_server_and_prints_the_report(repo, server, conn, filings, capsys):
    conn.close()
    server.chat_replies += [chat_reply(said("financing")), chat_reply(said("contract")),
                            chat_reply(said("weather"))]
    assert label_llm_pipeline.main(["--source", "dart", "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert f"라벨러 {LABELER} (범주 1판), 출처 dart" in out
    assert "이번에 붙인 것 3건, 그중 답을 읽지 못한 것 1건, 아직 안 붙인 것 2건" in out
    assert "걸린 시간" in out and "건당" in out
    assert "증자·감자·사채 (financing): 1건" in out and "실적 (earnings): 0건" in out
    assert "답을 읽지 못함 (parse_fail): 1건" in out
    sent = server.chat_bodies
    assert [body["messages"][1]["content"] for body in sent] == [f"제목: {title}" for title in TITLES[:3]]
    assert server.steps == ["모델 목록", "모델 내리기", "맨 처음 물음", "물음", "물음", "물음"]
    assert server.first_question_bodies[0]["messages"][0] == sent[0]["messages"][0]   # 같은 지시문으로
    assert sent[0]["options"]["temperature"] == 0 and sent[0]["options"]["num_ctx"] == 2048
    assert "shareholder_return" in sent[0]["format"]["properties"]["category"]["enum"]
    assert "- earnings: 실적" in sent[0]["messages"][0]["content"]


def test_one_call_labels_with_the_labeler_the_settings_describe(repo, server, conn, filings, categories):
    conn.close()
    server.chat_replies += [chat_reply(said("legal"))] * 2
    result = run_llm_labeling(load_settings(repo / "configs"), categories, source="dart", limit=2)
    assert (result.labeler, result.stop_reason) == (LABELER, None)
    assert (result.counts["labeled"], result.counts["remaining"]) == (2, 3)


def test_one_call_returns_the_reason_instead_of_raising_when_the_llm_stops(repo, server, conn, filings, categories):
    conn.close()
    server.chat_replies += [chat_reply(said("legal")), *[error_reply(503, "모델을 올리는 중")] * 3]
    result = run_llm_labeling(load_settings(repo / "configs"), categories, source="dart")
    assert "3번 물었지만 답을 받지 못했습니다" in result.stop_reason
    assert result.counts["labeled"] == 1 and "remaining" not in result.counts


def test_main_stops_with_exit_code_1_and_a_later_run_continues(repo, server, conn, filings, capsys):
    conn.close()
    server.chat_replies += [chat_reply(said("other")), chat_reply(said("other")),
                            *[error_reply(503, "모델을 올리는 중")] * 3]
    assert label_llm_pipeline.main(["--source", "dart"]) == 1
    out = capsys.readouterr().out
    assert "멈춤: 3번 물었지만 답을 받지 못했습니다" in out and "응답 코드 503" in out
    assert "멈추기 전에 붙여서 저장한 것 2건" in out
    server.chat_replies += [chat_reply(said("legal"))] * 3
    assert label_llm_pipeline.main(["--source", "dart"]) == 0
    assert "이번에 붙인 것 3건, 그중 답을 읽지 못한 것 0건, 아직 안 붙인 것 0건" in capsys.readouterr().out


def test_main_says_so_when_the_server_does_not_have_the_model(repo, server, capsys):
    server.models.clear()
    assert label_llm_pipeline.main(["--source", "dart"]) == 1
    out = capsys.readouterr().out
    assert "멈춤: Ollama에 모델이 없습니다: fake-model:1b" in out
    assert "멈추기 전에 붙여서 저장한 것 0건" in out
    assert server.chat_bodies == []


def test_main_says_so_when_the_server_is_off(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert label_llm_pipeline.main(["--source", "dart"]) == 1
    out = capsys.readouterr().out
    assert "멈춤: Ollama에 닿지 못했습니다" in out and "멈추기 전에 붙여서 저장한 것 0건" in out


def test_main_with_demo_labels_the_demo_data_and_leaves_the_real_data_alone(repo, server, settings, capsys):
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)        # 견본 공시로 한 바퀴를 먼저 돌린다
    server.chat_replies += [chat_reply(said("other"))] * 4
    assert label_llm_pipeline.main(["--source", "dart", "--demo", "--limit", "4"]) == 0
    assert "이번에 붙인 것 4건" in capsys.readouterr().out
    demo = connect(settings.for_demo().db_file)
    try:
        assert count_labels(demo, LABELER) == 4
    finally:
        demo.close()
    assert not settings.db_file.exists()                        # 실제 자료 쪽에는 DB조차 생기지 않는다


@pytest.mark.parametrize("argv", [[], ["--source", "blog"], ["--source", "dart", "--limit", "0"],
                                   ["--source", "dart", "--limit", "많이"], ["dart"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        label_llm_pipeline.main(argv)


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.label_llm", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--source" in done.stdout and "--demo" in done.stdout


# ── 2판: 근거와 이유도 받는 프롬프트로 돌리기 ──────────────────────────────────

LABELER_P2 = "llm:fake-model-1b:p2"


def explained(category: str, evidence: str, reason: str = "제목에 그렇게 적혀 있습니다.") -> str:
    """모델이 2판에 답했을 때의 답 원문."""
    return json.dumps({"category": category, "evidence": evidence, "reason": reason}, ensure_ascii=False)


def with_prompt(settings, version: int):
    return replace(settings, llm=replace(settings.llm, prompt_version=version))


def run_p2(settings, conn, categories, client, **options):
    return run(with_prompt(settings, 2), conn, categories, client, **options)


def test_an_explaining_prompt_gets_a_longer_answer_and_a_plain_one_does_not(settings):
    llm = settings.llm
    first, second = load_prompt(settings.prompt_file, 1), load_prompt(with_prompt(settings, 2).prompt_file, 2)
    assert llm.explained_max_output_tokens > llm.max_output_tokens
    assert answer_token_limit(llm, first) == llm.max_output_tokens
    assert answer_token_limit(llm, second) == llm.explained_max_output_tokens


def test_a_client_made_without_a_limit_uses_the_settings_and_a_given_limit_wins(settings):
    llm = settings.llm                                    # 태그, 테마, 대화는 길이를 주지 않고 만든다
    assert make_llm_client(llm).client.max_output_tokens == llm.max_output_tokens == 40
    assert make_llm_client(llm, 77).client.max_output_tokens == 77


def test_the_second_prompts_labeler_asks_with_the_longer_limit(repo, categories):
    settings = with_prompt(load_settings(repo / "configs"), 2)
    labeler = make_llm_labeler(settings, categories)
    assert labeler.labeler == "llm:qwen3-8b:p2" and labeler.prompt.explains
    assert labeler.client.client.max_output_tokens == settings.llm.explained_max_output_tokens


def test_the_first_prompts_labeler_still_asks_with_the_short_limit(repo, categories):
    settings = load_settings(repo / "configs")
    labeler = make_llm_labeler(settings, categories)
    assert settings.llm.prompt_version == 1 and not labeler.prompt.explains
    assert labeler.client.client.max_output_tokens == settings.llm.max_output_tokens == 40


def test_an_explained_answer_is_stored_whole_and_read_back_as_evidence(settings, conn, categories, filings):
    answers = [explained("financing", "유상증자"), explained("contract", "없는 말"),
               explained("legal", "소송", "회사에 악재입니다.")]
    run_p2(settings, conn, categories, FakeClient(answers), limit=3)
    stored = [get_label(conn, document.doc_id, LABELER_P2) for document in filings[:3]]
    assert [label.evidence for label in stored] == answers                     # 답 원문이 그대로 남는다
    read = [llm_evidence(document.title, label, categories) for document, label in zip(filings, stored)]
    assert read[0].phrases == ("유상증자",) and read[0].notes == ()
    assert read[1].phrases == () and "제목에 없어서 뺐습니다" in read[1].notes[0]   # 제목 "공급계약 체결"에 없는 말
    assert read[2].phrases == ("소송",) and "악재" not in read[2].reason


def test_an_answer_cut_off_by_the_length_limit_is_kept_as_parse_fail_and_nothing_is_made_up(
        settings, conn, categories, filings):
    cut_off = '{"category": "financing", "evidence": "유상증자", "reason": "회사가 새로 주식을'      # 닫히지 않은 답
    counts = run_p2(settings, conn, categories, FakeClient([cut_off]), limit=1)
    label = get_label(conn, filings[0].doc_id, LABELER_P2)
    assert (counts["labeled"], counts["parse_fail"], label.category) == (1, 1, PARSE_FAIL)
    read = llm_evidence(filings[0].title, label, categories)
    assert read.phrases == () and "읽지 못해" in read.reason and "주식" not in read.reason


def test_the_two_prompts_label_the_same_filings_side_by_side(settings, conn, categories, filings):
    run(settings, conn, categories, FakeClient([said("other")] * 5))
    before = [get_label(conn, document.doc_id, LABELER) for document in filings]
    run_p2(settings, conn, categories, FakeClient([explained("financing", "유상증자")] * 5))
    assert count_labels(conn, LABELER) == 5 and count_labels(conn, LABELER_P2) == 5
    assert [get_label(conn, document.doc_id, LABELER) for document in filings] == before   # 1판 라벨은 그대로
    assert get_label(conn, filings[0].doc_id, LABELER_P2).category == "financing"


def test_the_run_of_the_second_prompt_records_its_own_conditions(settings, conn, categories, filings):
    run_p2(settings, conn, categories, FakeClient([explained("other", "")] * 2), limit=2)
    config = last_run(conn, RUN_KIND)["config"]
    second = load_prompt(with_prompt(settings, 2).prompt_file, 2)
    assert (config["labeler"], config["prompt_version"]) == (LABELER_P2, 2)
    assert config["prompt_fingerprint"] == second.fingerprint
    assert config["max_output_tokens"] == settings.llm.explained_max_output_tokens


def test_main_with_prompt_2_asks_for_evidence_and_reason_and_leaves_the_settings_alone(
        repo, server, conn, filings, capsys):
    conn.close()
    server.chat_replies += [chat_reply(explained("financing", "유상증자")), chat_reply(explained("contract", "공급계약"))]
    assert label_llm_pipeline.main(["--source", "dart", "--limit", "2", "--prompt", "2"]) == 0
    out = capsys.readouterr().out
    assert f"라벨러 {LABELER_P2} (범주 1판), 출처 dart" in out
    assert "프롬프트 2판, 답의 최대 길이 200토큰" in out
    assert "이번에 붙인 것 2건, 그중 답을 읽지 못한 것 0건, 아직 안 붙인 것 3건" in out
    body = server.chat_bodies[0]
    assert list(body["format"]["properties"]) == ["category", "evidence", "reason"]
    assert body["options"]["num_predict"] == 200
    assert "- evidence:" in body["messages"][0]["content"]
    assert load_settings(repo / "configs").llm.prompt_version == 1               # 설정 파일은 그대로다


def test_main_without_prompt_uses_the_settings_and_says_which(repo, server, conn, filings, capsys):
    conn.close()
    server.chat_replies += [chat_reply(said("other"))]
    assert label_llm_pipeline.main(["--source", "dart", "--limit", "1"]) == 0
    assert "프롬프트 1판, 답의 최대 길이 40토큰" in capsys.readouterr().out
    body = server.chat_bodies[0]
    assert list(body["format"]["properties"]) == ["category"] and body["options"]["num_predict"] == 40


def test_main_with_prompt_1_asks_exactly_as_the_settings_do(repo, server, conn, filings, capsys):
    conn.close()
    server.chat_replies += [chat_reply(said("other"))]
    assert label_llm_pipeline.main(["--source", "dart", "--limit", "1", "--prompt", "1"]) == 0
    assert f"라벨러 {LABELER} " in capsys.readouterr().out
    body = server.chat_bodies[0]
    assert list(body["format"]["properties"]) == ["category"]
    assert (body["options"]["num_predict"], body["options"]["num_ctx"]) == (40, 2048)   # 판 말고는 아무것도 안 바뀐다


def test_main_with_a_prompt_that_has_no_file_stops_before_asking(repo, server, conn, filings, capsys):
    conn.close()
    assert label_llm_pipeline.main(["--source", "dart", "--prompt", "9"]) == 2
    assert "그 판의 프롬프트 파일이 없습니다: label_p9.toml" in capsys.readouterr().out
    assert server.steps == []                                                   # Ollama에 아무것도 묻지 않았다


@pytest.mark.parametrize("prompt", ["0", "-1", "둘", "2.0"])
def test_main_rejects_a_prompt_number_that_is_not_a_positive_whole_number(repo, prompt):
    with pytest.raises(SystemExit):
        label_llm_pipeline.main(["--source", "dart", "--prompt", prompt])


def test_one_call_says_which_prompt_and_limit_it_used_even_when_it_stops(repo, server, conn, filings, categories):
    conn.close()
    settings = with_prompt(load_settings(repo / "configs"), 2)
    server.chat_replies += [chat_reply(explained("legal", "소송"))]
    done = run_llm_labeling(settings, categories, source="dart", limit=1)
    assert (done.labeler, done.prompt_version, done.max_output_tokens, done.stop_reason) == (LABELER_P2, 2, 200, None)
    server.stop()
    stopped = run_llm_labeling(settings, categories, source="dart")
    assert stopped.stop_reason is not None
    assert (stopped.prompt_version, stopped.max_output_tokens) == (2, 200)


def test_main_with_demo_and_prompt_2_labels_the_demo_data_with_the_second_prompt(repo, server, settings, capsys):
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    server.chat_replies += [chat_reply(explained("other", ""))] * 2
    assert label_llm_pipeline.main(["--source", "dart", "--demo", "--limit", "2", "--prompt", "2"]) == 0
    assert "프롬프트 2판" in capsys.readouterr().out
    demo = connect(settings.for_demo().db_file)
    try:
        assert (count_labels(demo, LABELER_P2), count_labels(demo, LABELER)) == (2, 0)
    finally:
        demo.close()
    assert not settings.db_file.exists()
