import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fake_llm_server import CONFIRM_MODEL, FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.settings import load_settings
from kmec.domain.theme_traps import DROP, KEEP, UNDECIDED, ThemeTrap, ThemeTrapSet
from kmec.domain.themes import ThemeBucket, ThemeGroup
from kmec.label.theme_baselines import bucket_text
from kmec.label.theme_llm import UNREADABLE, ChoiceQuestion, ThemePrompt, make_confirmer
from kmec.pipelines import theme_traps as theme_traps_pipeline
from kmec.pipelines.result_files import save_record
from kmec.pipelines.theme_traps import (
    BUCKET_METHOD,
    CONFIRMED_METHOD,
    FAR_WORD,
    SIBLING_METHOD,
    SIMILARITY_METHOD,
    WORD_METHOD,
    YES_NO_METHOD,
    MethodResult,
    TrapOutcome,
    check_buckets,
    choice_result,
    compare_methods,
    confirmed_result,
    name_similarities,
    result_file,
    result_record,
    run_theme_traps,
    vector_results,
    word_rule_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# 아래 칸과 제목은 모두 시험용으로 지어낸 것이다.
SUN = ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일")
WIND = ThemeBucket("바람", "바람으로 전기를 만드는 일")
NAMED = ThemeTrap("가나다, 햇빛 발전소 준공", "이름이 든 제목", KEEP)
HINTED = ThemeTrap("지붕 위 판으로 전기 만든다", "돌려 말한 제목", KEEP)
SIBLING = ThemeTrap("라마바, 바람 발전기 수출", "옆 테마", DROP)
STRAY = ThemeTrap("햇빛 좋은 날 나들이 인파", "엉뚱한 제목", DROP)
MIXED = ThemeTrap("햇빛·바람 함께 짓는다", "둘 다 나온 제목", UNDECIDED)
TRAPS = (NAMED, HINTED, SIBLING, STRAY, MIXED)
TRAP_SET = ThemeTrapSet("햇빛", ("햇빛",), ThemeGroup((SUN, WIND)), TRAPS)

QUESTION = ChoiceQuestion("칸을 고른다", "제목: {title}", ("햇빛", "바람", "관계없음"), kept_choice="햇빛")
YES_NO_PROMPT = ThemePrompt(
    1, '"{target}"({target_description})의 기사인가. {siblings}의 기사는 "{no}"다.', "제목: {title}")
RIGHT_BUCKETS = {NAMED: "햇빛", HINTED: "햇빛", SIBLING: "바람", STRAY: "관계없음", MIXED: "바람"}

TRAP_FILE_TEXT = '''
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

[[groups]]
kind = "돌려 말한 제목"
expect = "keep"
titles = ["지붕 위 판으로 전기 만든다"]

[[groups]]
kind = "옆 테마"
expect = "drop"
titles = ["라마바, 바람 발전기 수출"]

[[groups]]
kind = "엉뚱한 제목"
expect = "drop"
titles = ["햇빛 좋은 날 나들이 인파"]

[[groups]]
kind = "둘 다 나온 제목"
expect = "undecided"
titles = ["햇빛·바람 함께 짓는다"]
'''


def said(choice: str) -> str:
    """모델이 그 답을 골랐을 때의 답 원문."""
    return json.dumps({"answer": choice}, ensure_ascii=False)


class FakeClient:
    """제목마다 정해 둔 답을 차례로 돌려주는 가짜 LLM. 답이 하나 남으면 그 답을 되풀이한다."""
    model = "fake-model:1b"

    def __init__(self, choices_by_trap: dict[ThemeTrap, str | list[str]]):
        self.choices = {trap.title: [choices] if isinstance(choices, str) else list(choices)
                        for trap, choices in choices_by_trap.items()}
        self.asked: list[str] = []

    def model_digest(self):
        return "sha256:fake-digest"

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        title = user.removeprefix("제목: ")
        self.asked.append(title)
        left = self.choices[title]
        return said(left.pop(0) if len(left) > 1 else left[0])


class FakeEmbedder:
    """글마다 정해 둔 벡터를 돌려주는 가짜 임베딩 모델."""
    model = "fake-embedder"

    def __init__(self, vector_by_text: dict[str, list[float]]):
        self.vector_by_text = vector_by_text
        self.asked: list[list[str]] = []

    def vectors(self, texts):
        self.asked.append(list(texts))
        return [self.vector_by_text[text] for text in texts]


# 2차원 벡터로 꾸민 것. 찾는 테마는 동쪽, 형제 테마는 북쪽을 가리킨다.
VECTORS = {
    bucket_text(SUN): [1.0, 0.0], bucket_text(WIND): [0.0, 1.0],
    NAMED.title: [1.0, 0.0],      # 찾는 테마와 같은 방향
    HINTED.title: [1.0, 1.0],     # 두 테마의 한가운데
    SIBLING.title: [0.0, 1.0],    # 형제 테마와 같은 방향
    STRAY.title: [2.0, 1.0],      # 찾는 테마 쪽으로 기울었다
    MIXED.title: [1.0, 0.5],
    "햇빛": [1.0, 0.0], "바람": [0.0, 1.0], FAR_WORD: [1.0, 1.0],
}


def kept_titles(result: MethodResult) -> list[str]:
    return [outcome.trap.title for outcome in result.outcomes if outcome.was_kept]


# ── 가른 결과 ─────────────────────────────────────────────────────────────────

def test_an_outcome_passes_when_it_matches_the_expected_answer():
    assert TrapOutcome(NAMED, was_kept=True, detail="햇빛").passed
    assert not TrapOutcome(NAMED, was_kept=False, detail="바람").passed
    assert TrapOutcome(SIBLING, was_kept=False, detail="바람").passed
    assert not TrapOutcome(SIBLING, was_kept=True, detail="햇빛").passed


def test_the_score_leaves_out_undecided_traps():
    result = MethodResult("방식", (TrapOutcome(NAMED, True, ""), TrapOutcome(SIBLING, True, ""),
                                  TrapOutcome(MIXED, True, "")))
    assert (result.right, result.total) == (1, 2)
    assert [outcome.trap for outcome in result.with_expect(UNDECIDED)] == [MIXED]


# ── LLM에 물어 가르기 ─────────────────────────────────────────────────────────

def test_only_the_kept_choice_keeps_a_title():
    client = FakeClient({**RIGHT_BUCKETS, HINTED: "관계없음", STRAY: "햇빛"})
    result = choice_result("방식", client, QUESTION, TRAPS)
    assert result.method == "방식"
    assert [(o.trap, o.was_kept, o.detail) for o in result.outcomes] == [
        (NAMED, True, "햇빛"), (HINTED, False, "관계없음"), (SIBLING, False, "바람"),
        (STRAY, True, "햇빛"), (MIXED, False, "바람"),
    ]
    assert (result.right, result.total) == (2, 4)
    assert client.asked == [trap.title for trap in TRAPS]


def test_an_unreadable_answer_does_not_keep_a_title():
    result = choice_result("방식", FakeClient({**RIGHT_BUCKETS, NAMED: "엉뚱한 답"}), QUESTION, TRAPS)
    assert (result.outcomes[0].was_kept, result.outcomes[0].detail) == (False, UNREADABLE)


def test_the_bucket_check_scores_the_first_pass_and_counts_repeated_answers():
    # HINTED는 처음(모델을 올리는 물음이 아닌 첫 바퀴)에 "햇빛", 둘째 바퀴에 "바람"이라고 답한다.
    client = FakeClient({**RIGHT_BUCKETS, NAMED: ["바람", "햇빛"], HINTED: ["햇빛", "바람"]})
    clock = iter([100.0, 102.5])
    check = check_buckets(client, QUESTION, TRAPS, timer=lambda: next(clock))
    assert check.result.method == BUCKET_METHOD
    assert (check.result.right, check.result.total) == (4, 4)     # 첫 바퀴는 모두 맞았다
    assert check.same_on_repeat == 4                              # 다섯 가운데 HINTED만 달라졌다
    assert check.seconds_per_title == 0.5                         # 2.5초에 다섯 개
    titles = [trap.title for trap in TRAPS]
    assert client.asked == [NAMED.title, *titles, *titles]        # 맨 앞은 모델을 올리려는 물음


# ── 견줄 방식 ─────────────────────────────────────────────────────────────────

def test_the_word_rule_keeps_titles_with_a_theme_word():
    result = word_rule_result(TRAP_SET)
    assert result.method == WORD_METHOD and "햇빛" in result.note
    assert kept_titles(result) == [NAMED.title, STRAY.title, MIXED.title]
    assert (result.right, result.total) == (2, 4)                 # 돌려 말한 진짜를 버리고 엉뚱한 제목을 남겼다


def test_vector_methods_keep_by_similarity_and_by_lead_over_siblings():
    embedder = FakeEmbedder(VECTORS)
    by_similarity, by_lead = vector_results(embedder, TRAP_SET)
    assert embedder.asked == [[trap.title for trap in TRAPS], [bucket_text(SUN)], [bucket_text(WIND)]]

    assert by_similarity.method == SIMILARITY_METHOD
    # 진짜의 점수 1.0과 0.707, 가짜의 점수 0.0과 0.894. 가장 많이 맞는 기준값은 0과 0.707의 가운데다.
    assert "기준값 0.3536" in by_similarity.note
    assert kept_titles(by_similarity) == [NAMED.title, HINTED.title, STRAY.title, MIXED.title]
    assert (by_similarity.right, by_similarity.total) == (3, 4)
    assert by_similarity.outcomes[1].detail == "+0.7071"

    assert by_lead.method == SIBLING_METHOD and by_lead.note == "기준값 0"
    assert kept_titles(by_lead) == [NAMED.title, STRAY.title, MIXED.title]   # 한가운데 제목은 앞서지 못해 버려진다
    assert (by_lead.right, by_lead.total) == (2, 4)


def test_theme_names_are_compared_with_the_target_name():
    assert name_similarities(FakeEmbedder(VECTORS), TRAP_SET) == {"바람": 0.0, FAR_WORD: 0.707}


def test_comparing_runs_the_four_other_methods_in_a_fixed_order():
    client = FakeClient({NAMED: "예", HINTED: "아니오", SIBLING: "아니오", STRAY: "아니오", MIXED: "예"})
    comparison = compare_methods(client, FakeEmbedder(VECTORS), TRAP_SET, YES_NO_PROMPT)
    assert [result.method for result in comparison.results] == [
        SIMILARITY_METHOD, SIBLING_METHOD, WORD_METHOD, YES_NO_METHOD]
    yes_no = comparison.results[-1]
    assert kept_titles(yes_no) == [NAMED.title, MIXED.title] and (yes_no.right, yes_no.total) == (3, 4)
    assert comparison.name_similarities == {"바람": 0.0, FAR_WORD: 0.707}


# ── 결과 파일 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, compared, expected", [
    ("qwen2.5:latest", False, "2026-01-06-theme-traps/traps2-qwen2.5-latest.json"),
    ("Some/Model:8B", True, "2026-01-06-theme-traps/traps2-some-model-8b-compare.json"),
])
def test_the_result_file_is_named_after_the_day_the_traps_and_the_model(tmp_path, model, compared, expected):
    path = result_file(tmp_path, "2026-01-06", 2, model, compared)
    assert path.relative_to(tmp_path).as_posix() == expected


def test_the_record_holds_the_conditions_and_every_title(tmp_path):
    client = FakeClient({**RIGHT_BUCKETS, STRAY: "햇빛"})
    clock = iter([0.0, 1.0])
    check = check_buckets(client, QUESTION, TRAPS, timer=lambda: next(clock))
    record = result_record({"model": "fake-model:1b"}, check, None)
    assert record["conditions"] == {"model": "fake-model:1b"}
    assert (record["same_on_repeat"], record["seconds_per_title"], record["name_similarities"]) == (5, 0.2, None)
    (method,) = record["methods"]
    assert (method["method"], method["right"], method["total"]) == (BUCKET_METHOD, 3, 4)
    assert method["outcomes"][3] == {"title": STRAY.title, "kind": "엉뚱한 제목", "expect": DROP,
                                     "kept": True, "detail": "햇빛"}

    path = tmp_path / "새 폴더" / "result.json"
    save_record(record, path)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == record
    assert STRAY.title in text and text.endswith("\n")            # 한글을 그대로 적는다


def test_the_record_lists_the_compared_methods_after_the_bucket_method():
    client = FakeClient(RIGHT_BUCKETS)
    clock = iter([0.0, 1.0])
    check = check_buckets(client, QUESTION, TRAPS, timer=lambda: next(clock))
    yes_no_client = FakeClient({trap: "아니오" for trap in TRAPS})
    comparison = compare_methods(yes_no_client, FakeEmbedder(VECTORS), TRAP_SET, YES_NO_PROMPT)
    record = result_record({}, check, comparison)
    assert [method["method"] for method in record["methods"]] == [
        BUCKET_METHOD, SIMILARITY_METHOD, SIBLING_METHOD, WORD_METHOD, YES_NO_METHOD]
    assert record["name_similarities"] == {"바람": 0.0, FAR_WORD: 0.707}


# ── 칸 고르기 뒤 테마 확인 ────────────────────────────────────────────────────

def bucket_result(buckets: dict[ThemeTrap, str]) -> MethodResult:
    clock = iter([0.0, 1.0])
    return check_buckets(FakeClient(buckets), QUESTION, TRAPS, timer=lambda: next(clock)).result


def test_only_titles_the_bucket_method_kept_are_asked_and_both_models_must_agree():
    drawn_in = {**RIGHT_BUCKETS, STRAY: "햇빛"}                    # 칸 고르기가 가짜 하나를 남겼다
    confirming_client = FakeClient({NAMED: "예", HINTED: "아니오", STRAY: "아니오"})
    confirmer = make_confirmer(confirming_client, YES_NO_PROMPT, TRAP_SET.group)
    result = confirmed_result(bucket_result(drawn_in), confirmer, "햇빛")
    assert confirming_client.asked == [NAMED.title, HINTED.title, STRAY.title]   # 걸러진 제목은 묻지 않는다
    assert [outcome.was_kept for outcome in result.outcomes] == [True, False, False, False, False]
    assert [outcome.detail for outcome in result.outcomes] == [
        "햇빛 → 확인됨", "햇빛 → 걸러짐", "바람", "햇빛 → 걸러짐", "바람"]
    assert (result.method, result.note) == (CONFIRMED_METHOD, "확인하는 모델 fake-model:1b")
    assert (result.right, result.total) == (3, 4)                 # 가짜는 걸러 냈지만 진짜 하나를 잃었다


def test_an_answer_the_confirming_model_did_not_give_properly_does_not_keep_the_title():
    confirming_client = FakeClient({NAMED: "글쎄요", HINTED: "예"})
    confirmer = make_confirmer(confirming_client, YES_NO_PROMPT, TRAP_SET.group)
    result = confirmed_result(bucket_result(RIGHT_BUCKETS), confirmer, "햇빛")
    named, hinted = result.outcomes[:2]
    assert (named.was_kept, named.detail) == (False, "햇빛 → 답을 읽지 못함")
    assert hinted.was_kept


def test_the_record_lists_the_confirmed_method_last():
    clock = iter([0.0, 1.0])
    check = check_buckets(FakeClient(RIGHT_BUCKETS), QUESTION, TRAPS, timer=lambda: next(clock))
    confirmer = make_confirmer(FakeClient({NAMED: "예", HINTED: "예"}), YES_NO_PROMPT, TRAP_SET.group)
    record = result_record({}, check, None, confirmed_result(check.result, confirmer, "햇빛"))
    assert [method["method"] for method in record["methods"]] == [BUCKET_METHOD, CONFIRMED_METHOD]
    assert record["methods"][1]["outcomes"][0]["detail"] == "햇빛 → 확인됨"


def test_the_result_file_of_a_confirmed_run_has_its_own_name(tmp_path):
    folder = tmp_path / "2026-01-06-theme-traps"
    assert result_file(tmp_path, "2026-01-06", 2, "qwen3:8b", False, True) == folder / "traps2-qwen3-8b-confirm.json"
    assert result_file(tmp_path, "2026-01-06", 2, "qwen3:8b", True, True) == (
        folder / "traps2-qwen3-8b-compare-confirm.json")


# ── 명령으로 실행 (가짜 Ollama) ─────────────────────────────────────────────────

TRAPS_NUMBER = 9
RIGHT_ANSWERS = ["햇빛", "햇빛", "바람", "관계없음", "바람"]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에, 시험용 테마 함정 한 벌을 넣는다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml").write_text(
        TRAP_FILE_TEXT, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\n', encoding="utf-8")
    yield fake
    fake.stop()


def bucket_check_replies(first_pass: list[str], second_pass: list[str] | None = None) -> list:
    """칸 고르기 검사가 받는 답: 모델을 올리려는 물음 하나, 첫 바퀴, 둘째 바퀴."""
    answers = [first_pass[0], *first_pass, *(second_pass or first_pass)]
    return [chat_reply(said(answer)) for answer in answers]


def embed_reply(vectors: list[list[float]]) -> tuple[int, bytes]:
    return 200, json.dumps({"embeddings": vectors}).encode("utf-8")


def test_main_passes_when_every_decided_trap_is_right(repo, server, capsys):
    server.chat_replies += bucket_check_replies(RIGHT_ANSWERS)
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER)]) == 0
    out = capsys.readouterr().out
    assert 'theme_traps_9.toml: 찾는 테마 "햇빛", 함정 5개 (진짜 2, 가짜 2, 답을 정하지 않음 1)' in out
    assert "모델 fake-model:1b, 칸 고르기 프롬프트 1판" in out
    assert "LLM 칸 고르기: 4개 중 4개 맞음" in out
    assert "진짜 (남아야 함): 2개 중 2개 남음" in out and "가짜 (걸러져야 함): 2개 중 2개 걸러 냄" in out
    assert "옆 테마: 1/1" in out
    assert "답을 정하지 않음 — 걸러짐 (답: 바람): [둘 다 나온 제목] 햇빛·바람 함께 짓는다" in out
    assert "두 번 물어 같은 칸을 고른 제목 5/5" in out
    assert "틀림" not in out and "방식별 맞은 수" not in out

    sent = server.chat_bodies
    assert len(sent) == 1 + 2 * 5
    assert sent[1]["messages"][1]["content"] == "제목: 가나다, 햇빛 발전소 준공"
    assert "- 햇빛: 햇빛으로 전기를 만드는 일\n- 바람: 바람으로 전기를 만드는 일\n- 관계없음:" in (
        sent[0]["messages"][0]["content"])
    assert sent[0]["format"]["properties"]["answer"]["enum"] == ["햇빛", "바람", "관계없음"]
    assert sent[0]["options"]["temperature"] == 0 and sent[0]["options"]["num_ctx"] == 2048
    assert not (repo / "results").exists()                        # --save 없이는 아무것도 적지 않는다
    assert not (repo / "data").exists()


def test_main_fails_and_names_the_wrong_titles(repo, server, capsys):
    wrong = ["햇빛", "관계없음", "바람", "햇빛", "햇빛"]            # 돌려 말한 진짜를 버리고 엉뚱한 제목을 남겼다
    server.chat_replies += bucket_check_replies(wrong, second_pass=RIGHT_ANSWERS)
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER)]) == 1
    out = capsys.readouterr().out
    assert "LLM 칸 고르기: 4개 중 2개 맞음" in out
    assert "틀림 — 진짜인데 걸러짐 (답: 관계없음): [돌려 말한 제목] 지붕 위 판으로 전기 만든다" in out
    assert "틀림 — 가짜인데 남음 (답: 햇빛): [엉뚱한 제목] 햇빛 좋은 날 나들이 인파" in out
    assert "답을 정하지 않음 — 남음 (답: 햇빛)" in out
    assert "두 번 물어 같은 칸을 고른 제목 2/5" in out


def test_comparing_asks_the_embedding_model_and_prints_every_method(repo, server, capsys):
    title_vectors = [VECTORS[trap.title] for trap in TRAPS]
    server.chat_replies += [
        *bucket_check_replies(RIGHT_ANSWERS),
        embed_reply(title_vectors), embed_reply([[1.0, 0.0]]), embed_reply([[0.0, 1.0]]),
        *(chat_reply(said(answer)) for answer in ["예", "아니오", "아니오", "아니오", "예"]),
        embed_reply([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
    ]
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER), "--compare"]) == 0
    out = capsys.readouterr().out
    assert "방식별 맞은 수 (4개 중)" in out
    assert "벡터 유사성만: 3 (진짜 2/2 남음, 가짜 1/2 걸러 냄) — 기준값 0.3536" in out
    assert "형제 테마끼리 견주기: 2 (진짜 1/2 남음, 가짜 1/2 걸러 냄) — 기준값 0" in out
    assert "낱말 규칙: 2 (진짜 1/2 남음, 가짜 1/2 걸러 냄) — 테마 낱말 햇빛" in out
    assert "LLM 예/아니오: 3 (진짜 1/2 남음, 가짜 2/2 걸러 냄)" in out
    assert "LLM 칸 고르기: 4 (진짜 2/2 남음, 가짜 2/2 걸러 냄)" in out
    assert '테마 이름끼리의 벡터 유사성 ("햇빛"과 견줌)' in out and "반도체: 0.707" in out

    embed_bodies = [body for _, path, body in server.received if path == "/api/embed"]
    assert [body["model"] for body in embed_bodies] == ["bge-m3"] * 4
    assert embed_bodies[1]["input"] == ["햇빛: 햇빛으로 전기를 만드는 일"]
    assert embed_bodies[3]["input"] == ["햇빛", "바람", "반도체"]
    yes_no_system = server.chat_bodies[-1]["messages"][0]["content"]
    assert '"햇빛" 테마의 기사인지 답한다' in yes_no_system and "다른 테마(바람)" in yes_no_system


def test_saving_writes_the_result_under_the_results_folder(repo, server, capsys):
    server.chat_replies += bucket_check_replies(RIGHT_ANSWERS)
    moment = datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc)     # 한국 날짜로는 1월 6일
    settings = load_settings(repo / "configs")
    assert run_theme_traps(settings, TRAPS_NUMBER, compare=False, save=True, now=lambda: moment) == 0
    path = repo / "results" / "2026-01-06-theme-traps" / "traps9-fake-model-1b.json"
    assert "제목별 결과를 적은 곳: results/2026-01-06-theme-traps/traps9-fake-model-1b.json" in (
        capsys.readouterr().out)
    record = json.loads(path.read_text(encoding="utf-8"))
    conditions = record["conditions"]
    assert conditions["measured_at"] == "2026-01-05T16:00:00+00:00"
    assert (conditions["traps_file"], conditions["target"]) == ("theme_traps_9.toml", "햇빛")
    assert conditions["traps"] == {KEEP: 2, DROP: 2, UNDECIDED: 1}
    assert (conditions["model"], conditions["model_digest"]) == ("fake-model:1b", "sha256:fake-digest")
    assert (conditions["num_ctx"], conditions["max_output_tokens"], conditions["seed"]) == (2048, 40, 0)
    assert conditions["think"] is False
    assert conditions["bucket_prompt"]["version"] == 1 and len(conditions["bucket_prompt"]["fingerprint"]) == 12
    assert "yes_no_prompt" not in conditions and "embedding_model" not in conditions
    assert [len(method["outcomes"]) for method in record["methods"]] == [5]


def test_another_model_can_be_named_on_the_command_line(repo, server, capsys):
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER), "--model", "other-model:3b"]) == 2
    assert "재지 못함: Ollama에 모델이 없습니다: other-model:3b" in capsys.readouterr().out
    assert server.chat_bodies == []


def test_a_server_that_is_off_means_not_measured(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER)]) == 2
    assert "재지 못함: Ollama에 닿지 못했습니다" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, reason", [
    (["--traps", "7"], "그 번호의 테마 함정 파일이 없습니다"),
    (["--traps", str(TRAPS_NUMBER), "--model", "이름이 아닌 것"], "llm.model은 모델 이름이어야 합니다"),
])
def test_a_run_that_cannot_start_says_why(repo, server, capsys, arguments, reason):
    assert theme_traps_pipeline.main(arguments) == 2
    out = capsys.readouterr().out
    assert "실행할 수 없음" in out and reason in out
    assert server.received == []


def test_a_broken_trap_file_is_reported_instead_of_crashing(repo, server, capsys):
    (repo / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml").write_text(
        TRAP_FILE_TEXT.replace('expect = "undecided"', 'expect = "maybe"'), encoding="utf-8")
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER)]) == 2
    assert "[테마 함정] 실행할 수 없음" in capsys.readouterr().out
    assert server.received == []


# ── 명령: 테마 확인도 재기 ────────────────────────────────────────────────────

@pytest.fixture
def confirming(repo, server):
    """설정이 가짜 Ollama에 있는 확인하는 모델을 보게 한다."""
    (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
    return server


def test_confirming_asks_the_confirming_model_about_the_titles_that_stayed(repo, confirming, capsys):
    drawn_in = ["햇빛", "햇빛", "바람", "햇빛", "바람"]             # 칸 고르기가 가짜 하나를 남겼다
    confirming.chat_replies += [*bucket_check_replies(drawn_in),
                                *(chat_reply(said(answer)) for answer in ["예", "아니오", "아니오"])]
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER), "--confirm"]) == 1   # 끝나는 값은 칸 고르기를 따른다
    out = capsys.readouterr().out
    assert "LLM 칸 고르기: 4개 중 3개 맞음" in out
    assert (f"칸 고르기 뒤 테마 확인 (확인하는 모델 {CONFIRM_MODEL}): 4개 중 3개 맞음 "
            "(진짜 1/2 남음, 가짜 2/2 걸러 냄)") in out
    assert "틀림 — 진짜인데 걸러짐 (답: 햇빛 → 걸러짐): [돌려 말한 제목] 지붕 위 판으로 전기 만든다" in out
    assert "방식별 맞은 수" not in out

    confirming_bodies = [body for body in confirming.chat_bodies if body["model"] == CONFIRM_MODEL]
    assert [body["messages"][1]["content"] for body in confirming_bodies] == [
        "제목: 가나다, 햇빛 발전소 준공", "제목: 지붕 위 판으로 전기 만든다", "제목: 햇빛 좋은 날 나들이 인파"]
    assert all('"햇빛" 테마의 기사인지 답한다' in body["messages"][0]["content"] for body in confirming_bodies)
    assert confirming.chat_bodies[-3:] == confirming_bodies        # 칸을 고르는 모델로 다 잰 뒤에 묻는다


def test_saving_a_confirmed_run_writes_the_confirming_conditions(repo, confirming, capsys):
    confirming.chat_replies += [*bucket_check_replies(RIGHT_ANSWERS), chat_reply(said("예")), chat_reply(said("예"))]
    moment = datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc)
    settings = load_settings(repo / "configs")
    assert run_theme_traps(settings, TRAPS_NUMBER, compare=False, confirm=True, save=True, now=lambda: moment) == 0
    name = "results/2026-01-06-theme-traps/traps9-fake-model-1b-confirm.json"
    assert f"제목별 결과를 적은 곳: {name}" in capsys.readouterr().out
    record = json.loads((repo / name).read_text(encoding="utf-8"))
    conditions = record["conditions"]
    assert (conditions["confirm_model"], conditions["confirm_model_digest"]) == (
        CONFIRM_MODEL, "sha256:fake-confirmer-digest")
    assert conditions["yes_no_prompt"]["version"] == 1 and "embedding_model" not in conditions
    assert [(method["method"], method["right"]) for method in record["methods"]] == [
        (BUCKET_METHOD, 4), (CONFIRMED_METHOD, 4)]


def test_a_confirming_model_that_is_not_on_the_server_stops_before_asking(repo, server, capsys):
    # 이 시험의 local.toml 은 confirm_model 을 적지 않아, base.toml 에 적힌 모델을 찾는다. 가짜 Ollama에는 그 모델이 없다.
    assert theme_traps_pipeline.main(["--traps", str(TRAPS_NUMBER), "--confirm"]) == 2
    assert "재지 못함: Ollama에 모델이 없습니다: qwen2.5:latest" in capsys.readouterr().out
    assert server.chat_bodies == []
