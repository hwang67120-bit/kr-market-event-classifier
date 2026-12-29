"""태그를 붙이는 방식 견주기. 회사와 제목은 모두 시험용으로 지어낸 것이다."""
import json
import shutil
from datetime import date
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from tag_fixtures import picked_one

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tag_answers import TagAnswer
from kmec.domain.tags import Tag, load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.label.tag_llm import TagResult
from kmec.label.theme_llm import NO, YES
from kmec.pipelines import compare_tag_methods
from kmec.pipelines.compare_tag_methods import MEASURED, NOT_MEASURED, measure_method, run_comparison
from kmec.pipelines.tag_measuring import TitledAnswer, TitlesNotStored, titled_answers
from kmec.store.db import add_document, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
ANSWERS_NUMBER = 9
CHIP, SNACK = "가나다전자, 새 HBM 공장 착공", "가나다, 신제품 과자 출시"
HBM = Tag("반도체", "HBM")


def news(number: int, title: str) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, date(2026, 1, 2))


CHIP_NEWS, SNACK_NEWS, NOT_STORED = news(1, CHIP), news(2, SNACK), news(3, "저장하지 않은 제목")


def answers_text(fingerprint: str) -> str:
    return f'''
version = 1
tag_set = "{fingerprint}"

[[answers]]
doc = "{CHIP_NEWS.doc_id}"
required = ["반도체/HBM"]
allowed = []
events = ["other"]

[[answers]]
doc = "{SNACK_NEWS.doc_id}"
required = []
allowed = []
events = ["other"]

[[answers]]
doc = "{NOT_STORED.doc_id}"
required = []
allowed = []
events = ["contract"]
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에, 시험용 정답 한 벌과 그 문서를 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    (configs / f"tag_answers_{ANSWERS_NUMBER}.toml").write_text(answers_text(fingerprint), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(fake.settings_text(), encoding="utf-8")
    yield fake
    fake.stop()


def settings_of(repo):
    return load_settings(repo / "configs")


def store(repo, *documents) -> None:
    conn = connect(settings_of(repo).db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()


def compare(repo, **options):
    options = {"answers_number": ANSWERS_NUMBER, "methods": ["D"], "repeat": 2, "limit": None,
               "with_events": False, "save": True} | options
    return run_comparison(settings_of(repo), **options)


# ── 한 방식 재기 ──────────────────────────────────────────────────────────────

class StubTagger:
    """제목마다 정해 둔 태그를 붙이는 가짜."""
    method = "D"

    def __init__(self, tags_by_title: dict):
        self.tags_by_title = tags_by_title
        self.asked: list[str] = []

    def tag(self, title: str) -> TagResult:
        self.asked.append(title)
        return TagResult(frozenset(self.tags_by_title.get(title, ())), questions=2, unread_answers=1)


def test_one_method_is_scored_against_the_answers():
    titled = [TitledAnswer(TagAnswer(CHIP_NEWS.doc_id, frozenset({HBM}), frozenset(), ("other",)), CHIP_NEWS),
              TitledAnswer(TagAnswer(SNACK_NEWS.doc_id, frozenset(), frozenset(), ("other",)), SNACK_NEWS)]
    tagger = StubTagger({CHIP: {HBM}, SNACK: {Tag("로봇")}})
    clock = iter([10.0, 13.0])
    run = measure_method(tagger, titled, timer=lambda: next(clock))
    assert run.tags_by_doc == {CHIP_NEWS.doc_id: {HBM}, SNACK_NEWS.doc_id: {Tag("로봇")}}
    assert run.score.upper == Counts(hit=1, wrong=1) and run.score.detail == Counts(hit=1)
    assert (run.seconds, run.questions, run.unread_answers) == (3.0, 4, 2)
    assert tagger.asked == [CHIP, CHIP, SNACK]          # 재기 전에 첫 제목을 한 번 먼저 묻는다. 그것은 세지 않는다


# ── 정답의 문서 찾기 ──────────────────────────────────────────────────────────

def test_answers_whose_documents_are_not_stored_are_left_out(repo):
    store(repo, CHIP_NEWS)
    answers = [TagAnswer(document.doc_id, frozenset(), frozenset(), ("other",)) for document in (CHIP_NEWS, NOT_STORED)]
    assert [item.document for item in titled_answers(settings_of(repo).db_file, answers)] == [CHIP_NEWS]


def test_measuring_is_refused_without_the_documents(repo):
    answers = [TagAnswer(CHIP_NEWS.doc_id, frozenset(), frozenset(), ("other",))]
    with pytest.raises(TitlesNotStored):
        titled_answers(settings_of(repo).db_file, answers)          # DB가 없다
    assert not settings_of(repo).db_file.exists()                   # 만들지도 않는다
    store(repo, SNACK_NEWS)
    with pytest.raises(TitlesNotStored):
        titled_answers(settings_of(repo).db_file, answers)          # DB는 있지만 정답의 문서가 없다


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def test_a_comparison_measures_twice_and_writes_the_result_without_titles(repo, server, capsys):
    store(repo, CHIP_NEWS, SNACK_NEWS)
    # 방식 D는 낱말이 든 제목(HBM)만 묻는다. 잴 때마다: 먼저 한 번, 그리고 재면서 한 번.
    server.chat_replies += [chat_reply(picked_one(YES))] * 2 + [chat_reply(picked_one(YES)), chat_reply(picked_one(NO))]
    assert compare(repo) == MEASURED
    out = capsys.readouterr().out
    assert "제목 2개 (DB에 없어 뺀 것 1개)" in out and "방식 D" in out
    assert "1번째: 상위 태그 정밀도 1.00, 재현율 1.00, F1 1.00 (맞음 1, 놓침 0, 틀림 0)" in out
    assert "2번째: 상위 태그 정밀도 없음, 재현율 0.00, F1 없음 (맞음 0, 놓침 1, 틀림 0)" in out
    assert "찾아야 할 제목 1개 중 놓친 제목 1개" in out
    assert "두 번 잰 결과가 같은 제목: 50.0%" in out

    files = list((repo / "results").rglob("*.json"))
    assert [path.name for path in files] == [f"answers{ANSWERS_NUMBER}-fake-model-1b-p1-D.json"]
    text = files[0].read_text(encoding="utf-8")
    assert CHIP not in text and SNACK not in text and "가나다" not in text      # 제목은 적지 않는다
    record = json.loads(text)
    assert record["conditions"]["titles"] == 2 and record["conditions"]["documents_not_in_db"] == 1
    assert [run["tags"][CHIP_NEWS.doc_id] for run in record["runs"]] == [["반도체/HBM"], []]
    assert "events" not in record


def test_each_run_starts_from_an_unloaded_model(repo, server):
    store(repo, CHIP_NEWS, SNACK_NEWS)
    server.chat_replies += [chat_reply(picked_one(NO))] * 4
    compare(repo, save=False)
    assert server.steps.count("모델 내리기") == 2                     # 두 번 쟀으니 두 번 내렸다
    assert not (repo / "results").exists()


def test_events_are_measured_when_asked(repo, server, capsys):
    store(repo, CHIP_NEWS, SNACK_NEWS)
    server.chat_replies += [chat_reply(picked_one(NO))] * 2
    server.chat_replies += [chat_reply('{"category": "other"}'), chat_reply('{"category": "contract"}')]
    assert compare(repo, repeat=1, with_events=True) == MEASURED
    assert "사건의 종류 (라벨러 llm:fake-model-1b:p1): 2개 중 1개 맞음" in capsys.readouterr().out
    record = json.loads(next((repo / "results").rglob("*.json")).read_text(encoding="utf-8"))
    assert record["events"]["right"] == 1
    assert record["events"]["by_category"]["other"] == {"hit": 1, "missed": 1, "wrong": 0, "precision": 1.0,
                                                        "recall": 0.5, "f1": pytest.approx(2 / 3)}


def test_the_words_only_method_is_measured_without_a_server(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    store(repo, CHIP_NEWS, SNACK_NEWS)
    assert compare(repo, methods=["E"]) == MEASURED
    out = capsys.readouterr().out
    assert "방식 E" in out and "물은 횟수 0.00번" in out
    assert "두 번 잰 결과가 같은 제목: 100.0%" in out
    record = json.loads(next((repo / "results").rglob("*-E.json")).read_text(encoding="utf-8"))
    assert record["conditions"]["model_digest"] is None
    words_fingerprint = load_tags(repo / "configs" / "tags.toml").words_fingerprint
    assert record["conditions"]["tag_set"]["words_fingerprint"] == words_fingerprint
    assert [run["tags"][CHIP_NEWS.doc_id] for run in record["runs"]] == [["반도체/HBM"]] * 2


def test_limit_measures_only_the_first_answers(repo, server, capsys):
    store(repo, CHIP_NEWS, SNACK_NEWS)
    server.chat_replies += [chat_reply(picked_one(YES))] * 2
    compare(repo, repeat=1, limit=1, save=False)
    assert "제목 1개" in capsys.readouterr().out


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_main_says_why_it_cannot_measure(repo, capsys):
    assert compare_tag_methods.main(["--answers", str(ANSWERS_NUMBER)]) == NOT_MEASURED       # DB가 없다
    assert "잴 수 없음" in capsys.readouterr().out
    assert compare_tag_methods.main(["--answers", "8"]) == NOT_MEASURED                       # 없는 정답 파일
    assert "잴 수 없음" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--methods", "Z"], ["--methods", "AA"], ["--methods", ""], ["--repeat", "0"],
                                  ["--limit", "0"], ["--unknown"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        compare_tag_methods.main(argv)
