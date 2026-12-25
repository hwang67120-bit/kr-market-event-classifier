"""뉴스에 태그를 붙여 저장하는 명령. 회사와 제목은 모두 시험용으로 지어낸 것이다."""
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from tag_fixtures import picked_many

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tags import Tag, load_tags
from kmec.label.tag_llm import tagger_name
from kmec.pipelines import tag_news
from kmec.pipelines.label_llm import STOPS
from kmec.pipelines.tag_news import RUN_KIND, run_news_tagging
from kmec.store.db import add_document, connect
from kmec.store.news_tags import get_news_tags
from kmec.store.runs import last_run

REPO_ROOT = Path(__file__).resolve().parents[2]
CHIP, SNACK, SHIP = "가나다전자, 새 HBM 공장 착공", "가나다, 신제품 과자 출시", "라마바중공업, 컨테이너선 2척 수주"
HBM, CONTAINER_SHIP = Tag("반도체", "HBM"), Tag("조선", "컨테이너선")
FIRST_DAY = date(2026, 1, 2)


def replies(*answers: str) -> list:
    return [chat_reply(answer) for answer in answers]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 태그와 프롬프트는 실제 것을 쓴다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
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


def news(*titles: str) -> list[Document]:
    """제목마다 뉴스 한 건. 뒤에 적은 제목일수록 날짜가 늦다."""
    return [Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001",
                     f"회사{number}", title, FIRST_DAY + timedelta(days=number))
            for number, title in enumerate(titles)]


def store(repo, documents) -> None:
    conn = connect(settings_of(repo).db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()


def stored_tags(repo, documents) -> list[frozenset | None]:
    """문서마다 지금 조건으로 붙어 있는 태그. 아직 붙여 보지 않았으면 None."""
    settings = settings_of(repo)
    name = tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method,
                       load_tags(settings.tags_file))
    conn = connect(settings.db_file)
    try:
        found = [get_news_tags(conn, document.doc_id, name) for document in documents]
    finally:
        conn.close()
    return [stored.tags if stored else None for stored in found]


def asked_titles(server) -> list[str]:
    """LLM에 물은 제목들 (차례대로)."""
    return [body["messages"][1]["content"].rsplit("제목: ", 1)[1] for body in server.chat_bodies]


def test_every_stored_news_gets_the_tags_the_model_chose(repo, server):
    stored = news(CHIP, SNACK, SHIP)
    store(repo, stored)
    server.chat_replies += replies(picked_many("반도체"), picked_many("HBM"),      # 상위를 고르고, 그 아래 세부를 고른다
                                   picked_many(),                                  # 맞는 상위 태그가 없다
                                   picked_many("조선"), picked_many("컨테이너선"))
    result = run_news_tagging(settings_of(repo))
    assert result.stop_reason is None and result.method == "C"
    assert stored_tags(repo, stored) == [{HBM}, frozenset(), {CONTAINER_SHIP}]
    counts = result.counts
    assert (counts["tagged"], counts["asked"], counts["same_title"], counts["with_tags"]) == (3, 3, 0, 2)
    assert (counts["remaining"], counts["unread_answers"]) == (0, 0)
    assert counts["by_tag"] == {"반도체/HBM": 1, "조선/컨테이너선": 1}
    assert asked_titles(server) == [CHIP, CHIP, SNACK, SHIP, SHIP]               # 날짜가 이른 것부터


def test_the_same_title_is_asked_once_and_gets_the_same_tags(repo, server):
    stored = news(CHIP, SNACK, CHIP)
    store(repo, stored)
    server.chat_replies += replies(picked_many("반도체"), picked_many("HBM"), picked_many())
    result = run_news_tagging(settings_of(repo))
    assert stored_tags(repo, stored) == [{HBM}, frozenset(), {HBM}]
    assert (result.counts["asked"], result.counts["same_title"], result.counts["tagged"]) == (2, 1, 3)
    assert asked_titles(server) == [CHIP, CHIP, SNACK]


def test_tagged_news_are_not_asked_again(repo, server):
    store(repo, news(SNACK))
    server.chat_replies += replies(picked_many())
    run_news_tagging(settings_of(repo))
    asked_before = len(server.chat_bodies)
    again = run_news_tagging(settings_of(repo))
    assert (again.counts["tagged"], again.counts["remaining"]) == (0, 0)
    assert len(server.chat_bodies) == asked_before


def test_limit_tags_only_that_many_and_the_next_run_goes_on(repo, server):
    stored = news(SNACK, CHIP)
    store(repo, stored)
    server.chat_replies += replies(picked_many())
    first = run_news_tagging(settings_of(repo), limit=1)
    assert (first.counts["tagged"], first.counts["remaining"]) == (1, 1)
    assert stored_tags(repo, stored) == [frozenset(), None]
    server.chat_replies += replies(picked_many("반도체"), picked_many())
    run_news_tagging(settings_of(repo))
    assert stored_tags(repo, stored) == [frozenset(), {Tag("반도체")}]             # 세부를 고르지 않으면 상위만 붙는다


def test_an_unreadable_answer_is_counted_and_the_document_is_still_marked(repo, server):
    stored = news(CHIP)
    store(repo, stored)
    server.chat_replies += replies("글자")
    result = run_news_tagging(settings_of(repo))
    assert stored_tags(repo, stored) == [frozenset()]
    assert result.counts["unread_answers"] == 1


def test_tags_already_stored_stay_when_the_server_stops_midway(repo, server):
    stored = news(SNACK, CHIP)
    store(repo, stored)
    server.chat_replies += replies(picked_many())          # 둘째 제목에 줄 답이 없다: Ollama가 탈이 난 것처럼 답한다
    result = run_news_tagging(settings_of(repo))
    assert result.stop_reason is not None and result.counts["tagged"] == 1
    assert stored_tags(repo, stored) == [frozenset(), None]
    conn = connect(settings_of(repo).db_file)
    assert last_run(conn, RUN_KIND)["status"] == "failed"
    conn.close()


def test_the_run_record_keeps_the_conditions(repo, server):
    store(repo, news(SNACK))
    server.chat_replies += replies(picked_many())
    result = run_news_tagging(settings_of(repo))
    conn = connect(settings_of(repo).db_file)
    record = last_run(conn, RUN_KIND)
    conn.close()
    config = record["config"]
    assert (config["tagger"], config["method"], config["source"]) == (result.tagger, "C", "news")
    assert config["tag_set"]["fingerprint"] == load_tags(settings_of(repo).tags_file).fingerprint
    assert record["counts"]["model_digest"] == "sha256:fake-digest"


def test_nothing_starts_when_the_server_is_off(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\n',
                                                 encoding="utf-8")
    with pytest.raises(STOPS, match="Ollama에 닿지 못했습니다"):
        run_news_tagging(settings_of(repo))
    assert not (repo / "data").exists()             # DB도 만들지 않았다
    assert tag_news.main([]) == tag_news.NOT_STARTED


def test_the_words_only_method_tags_without_a_server(repo):
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\n[tags]\nmethod = "E"\n', encoding="utf-8")
    stored = news(CHIP, SNACK, SHIP, CHIP)
    store(repo, stored)
    result = run_news_tagging(settings_of(repo))
    assert result.stop_reason is None and result.method == "E" and result.tagger.startswith("words:tag-e:")
    assert stored_tags(repo, stored) == [{HBM}, frozenset(), {CONTAINER_SHIP}, {HBM}]
    counts = result.counts
    assert (counts["tagged"], counts["with_tags"], counts["remaining"]) == (4, 3, 0)
    assert counts["model_digest"] is None                                         # 모델에 묻지 않았다


def test_main_prints_the_report(repo, server, capsys):
    store(repo, news(CHIP, CHIP))
    server.chat_replies += replies(picked_many("반도체"), picked_many("HBM"))
    assert tag_news.main([]) == tag_news.FINISHED
    out = capsys.readouterr().out
    assert "방식 C" in out and "출처 news" in out
    assert "이번에 붙여 본 문서 2건 (물은 제목 1개, 같은 제목이라 묻지 않은 것 1건), 그중 태그가 붙은 문서 2건" in out
    assert "반도체/HBM: 2건" in out


def test_main_reports_a_stop_and_rejects_bad_arguments(repo, server, capsys):
    store(repo, news(CHIP))
    assert tag_news.main([]) == tag_news.STOPPED_MIDWAY
    assert "멈춤" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        tag_news.main(["--limit", "0"])
