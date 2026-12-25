import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fake_llm_server import CONFIRM_MODEL, FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.document import Document, news_doc_id
from kmec.domain.real_title_traps import SEEN, UNDECIDED, UNSEEN, RealTitleTrap
from kmec.domain.settings import load_settings
from kmec.domain.themes import CONFIRMED, REJECTED, UNREAD_VERDICT
from kmec.pipelines import real_title_traps as pipeline
from kmec.pipelines.real_title_traps import PartResult, TrapOutcome, result_file, run_real_title_traps
from kmec.store.db import add_document, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS_NUMBER = 9
FIRST_DAY = date(2026, 1, 2)

# 아래 테마, 회사, 제목은 모두 시험용으로 지어낸 것이다.
THEME_FILE_TEXT = '''
target = "햇빛"
target_words = ["햇빛"]

[[themes]]
name = "햇빛"
description = "햇빛으로 전기를 만드는 일"

[[themes]]
name = "바람"
description = "바람으로 전기를 만드는 일"

[[groups]]
kind = "이름이 든 제목"
expect = "keep"
titles = ["가나다, 햇빛 발전소 준공"]
'''
# 보는 쪽: 관계없는 제목 둘. 안 보는 쪽: 햇빛 하나, 관계없는 것 하나, 답을 정하지 않은 것 하나.
TITLES = ["가나다, 새 과자 출시", "라마바, 대표 바뀐다", "가나다, 햇빛 발전소 준공",
          "사아자, 야구단 인수", "햇빛·바람 함께 짓는다"]
SEEN_TITLES, UNSEEN_TITLES = TITLES[:2], TITLES[2:]
RIGHT_SEEN, RIGHT_UNSEEN = ["관계없음", "관계없음"], ["햇빛", "관계없음", "바람"]


def doc_id(number: int) -> str:
    return news_doc_id("000001", f"https://news.example.invalid/{number}")


def trap_file_text(themes_from: int = TRAPS_NUMBER, sun_answer: str = "햇빛") -> str:
    return f'''
themes_from_traps = {themes_from}

[[groups]]
part = "seen"
answer = "관계없음"
doc_ids = ["{doc_id(0)}", "{doc_id(1)}"]

[[groups]]
part = "unseen"
answer = "{sun_answer}"
doc_ids = ["{doc_id(2)}"]

[[groups]]
part = "unseen"
answer = "관계없음"
doc_ids = ["{doc_id(3)}"]

[[groups]]
part = "unseen"
answer = "undecided"
doc_ids = ["{doc_id(4)}"]
'''


def documents(titles=TITLES) -> list[Document]:
    return [Document(doc_id(number), "news", "000001", f"회사{number}", title, FIRST_DAY + timedelta(days=number))
            for number, title in enumerate(titles)]


def store(repo, docs) -> None:
    conn = connect(load_settings(repo / "configs").db_file)
    for document in docs:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에, 시험용 칸과 실제 제목 함정 한 벌을 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    (configs / f"theme_traps_{TRAPS_NUMBER}.toml").write_text(THEME_FILE_TEXT, encoding="utf-8")
    (configs / f"real_title_traps_{TRAPS_NUMBER}.toml").write_text(trap_file_text(), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\nretry_wait_seconds = 0\n', encoding="utf-8")
    yield fake
    fake.stop()


def replies(*answers: str) -> list:
    """모델을 올리려는 물음 하나에 이어, 모델이 그 답들을 차례로 고른 것처럼 꾸민 응답."""
    return [chat_reply(json.dumps({"answer": answer}, ensure_ascii=False)) for answer in (answers[0], *answers)]


def asked(server) -> list[str]:
    """LLM에 물은 제목들 (모델을 올리려는 첫 물음은 빼고, 차례대로)."""
    return [body["messages"][1]["content"].removeprefix("제목: ") for body in server.chat_bodies][1:]


def run(*arguments: str) -> int:
    return pipeline.main(["--traps", str(TRAPS_NUMBER), *arguments])


# ── 점수 내기 ─────────────────────────────────────────────────────────────────

def outcome(answer: str, chosen: str, part: str = UNSEEN, verdict: str | None = None) -> TrapOutcome:
    return TrapOutcome(RealTitleTrap(f"news:000001:{answer}-{chosen}", part, answer), "제목", chosen, verdict)


def test_an_outcome_passes_only_when_the_answer_bucket_was_chosen():
    assert outcome("햇빛", "햇빛").passed and outcome("관계없음", "관계없음").passed
    assert not outcome("관계없음", "햇빛").passed and not outcome("햇빛", "바람").passed


def test_a_part_result_sorts_outcomes_by_their_answer():
    drawn_in, missed = outcome("관계없음", "햇빛"), outcome("햇빛", "관계없음")
    right_sun, right_unrelated, open_one = outcome("햇빛", "햇빛"), outcome("관계없음", "관계없음"), outcome(UNDECIDED, "햇빛")
    result = PartResult(UNSEEN, (drawn_in, missed, right_sun, right_unrelated, open_one), 0.1)
    assert result.decided == [drawn_in, missed, right_sun, right_unrelated]
    assert result.undecided == [open_one]
    assert result.unrelated == [drawn_in, right_unrelated]
    assert result.themed == [missed, right_sun]
    assert result.wrong == [drawn_in, missed]
    assert result.put_in("햇빛") == [drawn_in, right_sun]           # 답을 정하지 않은 것은 세지 않는다
    assert result.answered("햇빛") == [missed, right_sun]
    assert pipeline.right_count(result.put_in("햇빛")) == 1


def test_a_part_result_finds_outcomes_by_their_verdict():
    kept, dropped = outcome("햇빛", "햇빛", verdict=CONFIRMED), outcome("관계없음", "햇빛", verdict=REJECTED)
    open_kept, not_asked = outcome(UNDECIDED, "바람", verdict=CONFIRMED), outcome("관계없음", "관계없음")
    result = PartResult(UNSEEN, (kept, dropped, open_kept, not_asked), 0.1)
    assert result.with_verdict(CONFIRMED) == [kept, open_kept]     # 답을 정하지 않은 것도 넣는다
    assert result.with_verdict(REJECTED) == [dropped] and result.with_verdict(UNREAD_VERDICT) == []


# ── 재기 ──────────────────────────────────────────────────────────────────────

def test_both_parts_are_measured_and_all_right_ends_with_zero(repo, server, capsys):
    store(repo, documents())
    server.chat_replies += replies(*RIGHT_SEEN, *RIGHT_UNSEEN)
    assert run() == 0
    out = capsys.readouterr().out
    assert "real_title_traps_9.toml: 함정 5개 (보는 쪽 2, 안 보는 쪽 3), DB에 없어 재지 못하는 것 0개" in out
    assert "모델 fake-model:1b, 칸 고르기 프롬프트 1판" in out
    assert "보는 쪽: 2개 중 2개 맞음" in out and "안 보는 쪽: 2개 중 2개 맞음" in out
    assert '관계없는 제목: 1개 중 1개를 "관계없음"에 넣음' in out
    assert "테마 칸이 정답인 제목: 1개 중 1개를 맞는 칸에 넣음" in out
    assert "햇빛: LLM이 넣은 것 1개, 그중 맞은 것 1개, 정답이 이 칸인 것 1개" in out
    assert "답을 정하지 않음 1개 (점수에 넣지 않음) — 고른 칸: 바람 1" in out
    assert "틀림" not in out
    assert asked(server) == TITLES
    system = server.chat_bodies[0]["messages"][0]["content"]
    assert "- 햇빛: 햇빛으로 전기를 만드는 일\n- 바람: 바람으로 전기를 만드는 일\n- 관계없음:" in system
    assert not (repo / "results").exists()                        # --save 없이는 아무것도 적지 않는다


def test_titles_drawn_into_a_theme_bucket_are_counted_as_wrong(repo, server, capsys):
    store(repo, documents())
    server.chat_replies += replies("바람", "관계없음", "관계없음", "햇빛", "햇빛")
    assert run() == 1
    out = capsys.readouterr().out
    assert "보는 쪽: 2개 중 1개 맞음" in out and "안 보는 쪽: 2개 중 0개 맞음" in out
    assert '관계없는 제목: 2개 중 1개를 "관계없음"에 넣음' in out
    assert '관계없는 제목: 1개 중 0개를 "관계없음"에 넣음' in out
    assert "테마 칸이 정답인 제목: 1개 중 0개를 맞는 칸에 넣음" in out
    assert "햇빛: LLM이 넣은 것 1개, 그중 맞은 것 0개, 정답이 이 칸인 것 1개" in out
    assert "가나다" not in out                                     # --wrong 없이는 제목을 적지 않는다


def test_wrong_titles_are_listed_when_asked(repo, server, capsys):
    store(repo, documents())
    server.chat_replies += replies("바람", "관계없음", "관계없음", "관계없음", "햇빛")
    assert run("--wrong") == 1
    out = capsys.readouterr().out
    assert "틀림 — 정답 관계없음, 고른 칸 바람: 가나다, 새 과자 출시" in out
    assert "틀림 — 정답 햇빛, 고른 칸 관계없음: 가나다, 햇빛 발전소 준공" in out
    assert out.count("틀림 —") == 2                                # 답을 정하지 않은 것은 틀림으로 적지 않는다


@pytest.mark.parametrize("part, titles, answers", [(SEEN, SEEN_TITLES, RIGHT_SEEN),
                                                   (UNSEEN, UNSEEN_TITLES, RIGHT_UNSEEN)])
def test_one_part_can_be_measured_alone(repo, server, capsys, part, titles, answers):
    store(repo, documents())
    server.chat_replies += replies(*answers)
    assert run("--part", part) == 0
    assert asked(server) == titles
    out = capsys.readouterr().out
    assert ("안 보는 쪽:" in out) is (part == UNSEEN) and ("\n[실제 제목 함정] 보는 쪽:" in out) is (part == SEEN)


def test_documents_missing_from_the_db_are_left_out_and_counted(repo, server, capsys):
    store(repo, documents()[:3])                                   # 뒤의 두 문서는 DB에 없다
    server.chat_replies += replies(*RIGHT_SEEN, "햇빛")
    assert run() == 0
    out = capsys.readouterr().out
    assert "DB에 없어 재지 못하는 것 2개" in out and "안 보는 쪽: 1개 중 1개 맞음" in out
    assert asked(server) == TITLES[:3]


def test_a_part_with_no_stored_title_is_reported_as_not_measured(repo, server, capsys):
    store(repo, documents()[:2])                                   # 안 보는 쪽 문서가 하나도 없다
    server.chat_replies += replies(*RIGHT_SEEN)
    assert run("--part", UNSEEN) == 2
    assert "안 보는 쪽: 잴 제목이 없음" in capsys.readouterr().out


def test_another_prompt_version_can_be_named(repo, server, capsys):
    store(repo, documents())
    prompts = repo / "configs" / "prompts"
    second = (prompts / "theme_bucket_p1.toml").read_text(encoding="utf-8")
    second = second.replace("version = 1", "version = 2").replace("너는 뉴스 제목을", "둘째 판이다. 너는 뉴스 제목을")
    (prompts / "theme_bucket_p2.toml").write_text(second, encoding="utf-8")
    server.chat_replies += replies(*RIGHT_SEEN)
    assert run("--part", SEEN, "--prompt", "2") == 0
    assert "칸 고르기 프롬프트 2판" in capsys.readouterr().out
    assert server.chat_bodies[0]["messages"][0]["content"].startswith("둘째 판이다.")


# ── 결과 파일 ─────────────────────────────────────────────────────────────────

def test_the_result_file_is_named_after_the_day_the_model_the_prompt_and_the_parts(tmp_path):
    assert result_file(tmp_path, "2026-01-06", 1, "qwen2.5:latest", 2, [SEEN, UNSEEN]) == (
        tmp_path / "2026-01-06-real-title-traps" / "traps1-qwen2.5-latest-p2-seen-unseen.json")
    assert result_file(tmp_path, "2026-01-06", 1, "qwen3:8b", 1, [UNSEEN], True) == (
        tmp_path / "2026-01-06-real-title-traps" / "traps1-qwen3-8b-p1-unseen-confirm.json")


def test_saving_writes_document_numbers_but_no_titles(repo, server, capsys):
    store(repo, documents())
    server.chat_replies += replies(*RIGHT_SEEN, "햇빛", "바람", "바람")
    moment = datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc)     # 한국 날짜로는 1월 6일
    settings = load_settings(repo / "configs")
    assert run_real_title_traps(settings, TRAPS_NUMBER, parts=(SEEN, UNSEEN), list_wrong=False, save=True,
                                now=lambda: moment) == 1
    name = "results/2026-01-06-real-title-traps/traps9-fake-model-1b-p1-seen-unseen.json"
    assert f"문서별 결과를 적은 곳: {name}" in capsys.readouterr().out
    text = (repo / name).read_text(encoding="utf-8")
    assert not any(title in text for title in TITLES)             # 받은 제목은 저장소에 올리지 않는다
    record = json.loads(text)
    conditions = record["conditions"]
    assert conditions["measured_at"] == "2026-01-05T16:00:00+00:00"
    assert (conditions["traps_file"], conditions["documents_not_in_db"]) == ("real_title_traps_9.toml", 0)
    assert (conditions["model"], conditions["model_digest"]) == ("fake-model:1b", "sha256:fake-digest")
    assert (conditions["num_ctx"], conditions["max_output_tokens"], conditions["seed"]) == (2048, 40, 0)
    assert conditions["think"] is False
    assert conditions["bucket_prompt"]["version"] == 1 and len(conditions["bucket_prompt"]["fingerprint"]) == 12
    seen, unseen = record["parts"]
    assert (seen["part"], seen["right"], seen["total"]) == (SEEN, 2, 2)
    assert (unseen["part"], unseen["right"], unseen["total"]) == (UNSEEN, 1, 2)
    assert (unseen["unrelated_right"], unseen["unrelated_total"]) == (0, 1)
    assert (unseen["themed_right"], unseen["themed_total"]) == (1, 1)
    assert unseen["outcomes"] == [
        {"doc_id": doc_id(2), "answer": "햇빛", "chosen": "햇빛"},
        {"doc_id": doc_id(3), "answer": "관계없음", "chosen": "바람"},
        {"doc_id": doc_id(4), "answer": UNDECIDED, "chosen": "바람"},
    ]


# ── 매겨 둔 정답 보기 ─────────────────────────────────────────────────────────

def test_answers_are_shown_with_titles_without_asking_the_llm(repo, server, capsys):
    store(repo, documents())
    assert run("--answers") == 0
    out = capsys.readouterr().out
    assert "보는 쪽 2개: 관계없음 2" in out
    assert "안 보는 쪽 3개: 햇빛 1, 관계없음 1, 답을 정하지 않음 1" in out
    assert "[햇빛] 2026-01-04 회사2 | 가나다, 햇빛 발전소 준공" in out
    assert "[답을 정하지 않음] 2026-01-06 회사4 | 햇빛·바람 함께 짓는다" in out
    assert "새 과자" not in out and "야구단" not in out            # "관계없음"이 정답인 제목은 수만 적는다
    assert server.received == []


def test_all_answers_can_be_shown(repo, server, capsys):
    store(repo, documents())
    assert run("--answers", "all") == 0
    out = capsys.readouterr().out
    assert "[관계없음] 2026-01-02 회사0 | 가나다, 새 과자 출시" in out
    assert "[관계없음] 2026-01-05 회사3 | 사아자, 야구단 인수" in out
    assert server.received == []


# ── 잴 수 없을 때 ─────────────────────────────────────────────────────────────

def test_without_a_db_it_cannot_run_and_makes_no_db(repo, server, capsys):
    assert run() == 2
    assert "실행할 수 없음: DB가 없습니다" in capsys.readouterr().out
    assert not (repo / "data").exists() and server.received == []


def test_a_db_without_any_of_the_documents_cannot_be_measured(repo, server, capsys):
    store(repo, [Document(news_doc_id("000001", "https://news.example.invalid/other"), "news", "000001",
                          "회사", "다른 제목", FIRST_DAY)])
    assert run() == 2
    assert "함정의 문서가 하나도 없습니다" in capsys.readouterr().out
    assert server.received == []


def test_a_server_that_is_off_means_not_measured(repo, capsys):
    store(repo, documents())
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    assert run() == 2
    assert "재지 못함: Ollama에 닿지 못했습니다" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, reason", [
    (["--traps", "7"], "그 번호의 실제 제목 함정 파일이 없습니다"),
    (["--traps", str(TRAPS_NUMBER), "--prompt", "8"], "그 판의 칸 고르기 프롬프트 파일이 없습니다"),
    (["--traps", str(TRAPS_NUMBER), "--answers", "some"], '--answers 뒤에는 "all"만 붙일 수 있습니다'),
    (["--traps", str(TRAPS_NUMBER), "--model", "이름이 아닌 것"], "llm.model은 모델 이름이어야 합니다"),
])
def test_a_run_that_cannot_start_says_why(repo, server, capsys, arguments, reason):
    store(repo, documents())
    assert pipeline.main(arguments) == 2
    out = capsys.readouterr().out
    assert "실행할 수 없음" in out and reason in out
    assert server.received == []


@pytest.mark.parametrize("text, reason", [
    (trap_file_text(themes_from=7), "칸을 읽어 올 테마 함정 파일이 없습니다"),
    (trap_file_text(sun_answer="불"), "칸에 없는 정답이 있습니다"),
    (trap_file_text().replace('part = "seen"', 'part = "later"'), "part는"),
])
def test_a_broken_trap_file_is_reported_instead_of_crashing(repo, server, capsys, text, reason):
    store(repo, documents())
    (repo / "configs" / f"real_title_traps_{TRAPS_NUMBER}.toml").write_text(text, encoding="utf-8")
    assert run() == 2
    out = capsys.readouterr().out
    assert "[실제 제목 함정] 실행할 수 없음" in out and reason in out
    assert server.received == []


def test_measuring_writes_nothing_to_the_db(repo, server):
    store(repo, documents())
    db_file = load_settings(repo / "configs").db_file
    before = db_file.read_bytes()
    server.chat_replies += replies(*RIGHT_SEEN, *RIGHT_UNSEEN)
    assert run() == 0
    assert db_file.read_bytes() == before


# ── 테마 확인도 재기 ──────────────────────────────────────────────────────────

@pytest.fixture
def confirming(repo, server):
    """설정이 가짜 Ollama에 있는 확인하는 모델을 보게 한다."""
    (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
    return server


# 칸 고르기: 보는 쪽의 첫 제목을 "바람"으로 잘못 보내고, 안 보는 쪽은 햇빛·햇빛·바람으로 보낸다 (둘째가 잘못 간 것).
DRAWN_IN = ["바람", "관계없음", "햇빛", "햇빛", "바람"]


def test_confirming_counts_how_many_confirmed_titles_were_right(repo, confirming, capsys):
    store(repo, documents())
    confirming.chat_replies += [*replies(*DRAWN_IN),
                                *(chat_reply(json.dumps({"answer": answer}, ensure_ascii=False))
                                  for answer in ["아니오", "예", "예"]), chat_reply("글쎄요")]
    assert run("--confirm") == 1                                   # 끝나는 값은 칸 고르기를 따른다
    out = capsys.readouterr().out
    seen_out, unseen_out = out.split("안 보는 쪽: ")
    assert f"테마 확인 (확인하는 모델 {CONFIRM_MODEL}): 테마 칸으로 간 1개에 물음" in seen_out
    assert "확인됨 0개 = 정답 칸 0 + 정답이 아닌 칸 0 + 답을 정하지 않음 0" in seen_out
    assert "걸러짐 1개 = 정답 칸 0 + 정답이 아닌 칸 1 + 답을 정하지 않음 0" in seen_out
    assert f"테마 확인 (확인하는 모델 {CONFIRM_MODEL}): 테마 칸으로 간 3개에 물음" in unseen_out
    assert "확인됨 2개 = 정답 칸 1 + 정답이 아닌 칸 1 + 답을 정하지 않음 0" in unseen_out
    assert "걸러짐 0개 = 정답 칸 0 + 정답이 아닌 칸 0 + 답을 정하지 않음 0" in unseen_out
    assert "답을 읽지 못함 1개 = 정답 칸 0 + 정답이 아닌 칸 0 + 답을 정하지 않음 1" in unseen_out
    assert "가나다" not in out                                     # --wrong 없이는 제목을 적지 않는다

    confirming_bodies = [body for body in confirming.chat_bodies if body["model"] == CONFIRM_MODEL]
    assert [body["messages"][1]["content"].removeprefix("제목: ") for body in confirming_bodies] == [
        TITLES[0], TITLES[2], TITLES[3], TITLES[4]]               # "관계없음"으로 간 제목은 묻지 않는다
    assert ['"바람" 테마' in body["messages"][0]["content"] for body in confirming_bodies] == [True, False, False, True]
    assert confirming.chat_bodies[-4:] == confirming_bodies        # 칸을 고르는 모델로 두 쪽을 다 잰 뒤에 묻는다


def test_confirmed_titles_in_a_wrong_bucket_are_listed_when_asked(repo, confirming, capsys):
    store(repo, documents())
    confirming.chat_replies += [*replies(*DRAWN_IN),
                                *(chat_reply(json.dumps({"answer": answer}, ensure_ascii=False))
                                  for answer in ["아니오", "예", "예", "예"])]
    assert run("--confirm", "--wrong") == 1
    out = capsys.readouterr().out
    assert "확인됐는데 틀림 — 정답 관계없음, 고른 칸 햇빛: 사아자, 야구단 인수" in out
    assert out.count("확인됐는데 틀림 —") == 1                     # 걸러진 것과 답을 정하지 않은 것은 적지 않는다


def test_saving_a_confirmed_run_writes_the_verdicts_of_the_asked_titles(repo, confirming, capsys):
    store(repo, documents())
    confirming.chat_replies += [*replies(*RIGHT_SEEN, *RIGHT_UNSEEN),
                                *(chat_reply(json.dumps({"answer": answer}, ensure_ascii=False))
                                  for answer in ["예", "아니오"])]
    moment = datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc)
    settings = load_settings(repo / "configs")
    assert run_real_title_traps(settings, TRAPS_NUMBER, parts=(SEEN, UNSEEN), list_wrong=False, save=True,
                                confirm=True, now=lambda: moment) == 0
    name = "results/2026-01-06-real-title-traps/traps9-fake-model-1b-p1-seen-unseen-confirm.json"
    assert f"문서별 결과를 적은 곳: {name}" in capsys.readouterr().out
    text = (repo / name).read_text(encoding="utf-8")
    assert not any(title in text for title in TITLES)
    record = json.loads(text)
    conditions = record["conditions"]
    assert (conditions["confirm_model"], conditions["confirm_model_digest"]) == (
        CONFIRM_MODEL, "sha256:fake-confirmer-digest")
    assert conditions["yes_no_prompt"]["version"] == 1 and len(conditions["yes_no_prompt"]["fingerprint"]) == 12
    seen, unseen = record["parts"]
    assert all("verdict" not in outcome for outcome in seen["outcomes"])
    assert unseen["outcomes"] == [
        {"doc_id": doc_id(2), "answer": "햇빛", "chosen": "햇빛", "verdict": CONFIRMED},
        {"doc_id": doc_id(3), "answer": "관계없음", "chosen": "관계없음"},
        {"doc_id": doc_id(4), "answer": UNDECIDED, "chosen": "바람", "verdict": REJECTED},
    ]


def test_a_confirming_model_that_is_not_on_the_server_stops_before_asking(repo, server, capsys):
    # 이 시험의 local.toml 은 confirm_model 을 적지 않아, base.toml 에 적힌 모델을 찾는다. 가짜 Ollama에는 그 모델이 없다.
    store(repo, documents())
    assert run("--confirm") == 2
    assert "재지 못함: Ollama에 모델이 없습니다: qwen2.5:latest" in capsys.readouterr().out
    assert server.chat_bodies == []
