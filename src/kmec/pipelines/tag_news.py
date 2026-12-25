"""뉴스 제목에 태그를 붙여 저장한다 (docs/design.md 23번).

    python -m kmec.pipelines.tag_news
    python -m kmec.pipelines.tag_news --limit 50

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 한다.

태그: 뉴스 제목이 다루는 산업과 주제에 붙이는 이름표 (configs/tags.toml). 대화(news_chat)가 이것을 읽어 찾는다.

- 붙이는 방식은 설정의 [tags] method 를 따른다.
- 제목마다 묻고, 붙인 태그를 바로 저장한다. 중간에 끊겨도 붙인 것은 남고, 다시 실행하면 남은 것부터 이어서 한다.
- 같은 제목은 한 번만 묻는다. 제목이 같은 다른 문서에는 먼저 붙인 태그를 그대로 붙인다.
- 이미 붙인 문서는 다시 묻지 않는다. 모델, 프롬프트 판, 방식, 태그 묶음이 바뀌면 처음부터 새로 붙인다.
  예전에 붙인 것은 지우지 않는다.
- 문서를 빼지 않는다. 맞는 태그가 없는 제목도 "붙여 보았고 0개였다"고 적어 둔다.

끝나는 값: 0 = 끝까지 붙였음, 1 = Ollama 문제로 붙이다가 멈췄음, 2 = 시작하지 못했음.
"""
import argparse
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tags import InvalidTags, load_tags
from kmec.label.llm import InvalidPrompt
from kmec.label.tag_llm import METHOD_NAMES, NewsTagger, load_tag_prompt
from kmec.pipelines.collect import NEWS_SOURCE
from kmec.pipelines.label_llm import STOPS, ask_until_answered, make_llm_client, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import connect
from kmec.store.news_tags import (
    StoredTags,
    add_news_tags,
    count_documents_by_tag,
    count_documents_not_tagged,
    documents_not_tagged,
    tags_of_same_title,
)
from kmec.store.runs import current_commit, last_run, record_run

RUN_KIND = "tag_news"
TAG = "[뉴스 태그]"
FINISHED, STOPPED_MIDWAY, NOT_STARTED = 0, 1, 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def make_news_tagger(settings: Settings) -> NewsTagger:
    """설정대로 태그를 붙이는 것을 만든다. 아직 Ollama에 묻지는 않는다."""
    prompt = load_tag_prompt(settings.tag_prompt_file, settings.tags.prompt_version)
    return NewsTagger(make_llm_client(settings.llm), prompt, load_tags(settings.tags_file), settings.tags.method)


def _run_conditions(settings: Settings, tagger: NewsTagger, limit: int | None) -> dict:
    llm = settings.llm
    return {
        "tagger": tagger.name, "source": NEWS_SOURCE, "method": tagger.method, "model": llm.model,
        "num_ctx": llm.num_ctx, "max_output_tokens": llm.max_output_tokens, "first_question": llm.first_question,
        "tag_prompt": {"version": tagger.prompt.version, "fingerprint": tagger.prompt.fingerprint},
        "tag_set": {"version": tagger.tag_set.version, "fingerprint": tagger.tag_set.fingerprint,
                    "words_fingerprint": tagger.tag_set.words_fingerprint},
        "limit": limit,
    }


def tag_stored_news(settings: Settings, conn: sqlite3.Connection, tagger: NewsTagger, *,
                    limit: int | None = None, now: Callable[[], datetime] = _utc_now,
                    sleep: Callable[[float], None] = time.sleep,
                    timer: Callable[[], float] = time.monotonic) -> dict:
    """저장된 뉴스 가운데 이 tagger 가 아직 붙여 보지 않은 것에 태그를 붙인다. limit을 주면 그만큼만."""
    with record_run(conn, RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=_run_conditions(settings, tagger, limit), clock=now) as run:
        counts = run.counts
        counts.update(tagged=0, asked=0, same_title=0, with_tags=0, unread_answers=0, seconds=0.0)
        # 모델의 지문은 Ollama에 물어야 알 수 있어서, 시작할 때 적는 조건이 아니라 여기에 둔다.
        # LLM에 묻지 않는 방식이면 Ollama를 찾지 않는다.
        counts["model_digest"] = require_model(tagger.client) if tagger.asks_model else None
        started = timer()
        for document in documents_not_tagged(conn, NEWS_SOURCE, tagger.name, limit):
            stored = tags_of_same_title(conn, document.title, NEWS_SOURCE, tagger.name)
            if stored is None:
                result = ask_until_answered(partial(tagger.tag, document.title), settings.llm, sleep)
                stored = StoredTags(result.tags, result.unread_answers)
                counts["asked"] += 1
                counts["unread_answers"] += result.unread_answers
            else:
                counts["same_title"] += 1
            add_news_tags(conn, document.doc_id, tagger.name, stored, now(), run.run_id)
            counts["tagged"] += 1
            counts["with_tags"] += bool(stored.tags)
            counts["seconds"] = round(timer() - started, 2)
        counts["remaining"] = count_documents_not_tagged(conn, NEWS_SOURCE, tagger.name)
        counts["by_tag"] = {str(tag): documents
                            for tag, documents in count_documents_by_tag(conn, NEWS_SOURCE, tagger.name).items()}
        return dict(counts)


@dataclass(frozen=True, slots=True)
class NewsTaggingResult:
    """뉴스 태그를 한 번 돌린 결과."""
    tagger: str
    method: str
    counts: dict              # 붙인 건수 등. 멈췄으면 멈추기 전까지의 것
    stop_reason: str | None   # LLM 쪽 문제로 붙이다가 멈췄으면 그 이유. 끝까지 갔으면 None


def run_news_tagging(settings: Settings, *, limit: int | None = None) -> NewsTaggingResult:
    """설정대로 뉴스에 태그를 붙인다.

    시작도 하지 못하면(Ollama에 닿지 못함, 모델이 없음) STOPS를 올린다.
    붙이다가 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    tagger = make_news_tagger(settings)
    if tagger.asks_model:
        require_model(tagger.client)      # Ollama에 닿지 못하면 DB를 열기 전에 멈춘다
    conn = connect(settings.db_file)
    try:
        try:
            counts, stop_reason = tag_stored_news(settings, conn, tagger, limit=limit), None
        except STOPS as error:
            counts, stop_reason = last_run(conn, RUN_KIND)["counts"], str(error)
        return NewsTaggingResult(tagger.name, tagger.method, counts, stop_reason)
    finally:
        conn.close()


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _print_condition(result: NewsTaggingResult) -> None:
    print(f"{TAG} 태그를 붙인 쪽 {result.tagger}, 방식 {result.method} ({METHOD_NAMES[result.method]}), 출처 {NEWS_SOURCE}")


def _print_report(result: NewsTaggingResult) -> None:
    counts = result.counts
    asked, seconds = counts["asked"], counts["seconds"]
    per_title = f"물은 제목당 {seconds / asked:.2f}초" if asked else "제목당 시간 없음"
    _print_condition(result)
    print(f"{TAG} 이번에 붙여 본 문서 {counts['tagged']}건 (물은 제목 {asked}개, 같은 제목이라 묻지 않은 것 "
          f"{counts['same_title']}건), 그중 태그가 붙은 문서 {counts['with_tags']}건")
    print(f"{TAG} 읽지 못한 답 {counts['unread_answers']}개, 아직 안 붙여 본 문서 {counts['remaining']}건")
    print(f"{TAG} 걸린 시간 {seconds:.1f}초 ({per_title})")
    print(f"{TAG} 태그별 문서 수 (이 이름으로 지금까지 붙인 것. 문서 하나에 태그가 여러 개일 수 있다)")
    for tag, documents in counts["by_tag"].items():
        print(f"{TAG}   {tag}: {documents}건")


def _print_stop(result: NewsTaggingResult) -> None:
    _print_condition(result)
    print(f"{TAG} 멈춤: {result.stop_reason}")
    print(f"{TAG} 멈추기 전에 붙여서 저장한 것 {result.counts.get('tagged', 0)}건")


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.tag_news",
                                     description="뉴스 제목에 태그를 붙여 저장합니다.")
    parser.add_argument("--limit", type=int, default=None,
                        help="이번에 몇 건까지 붙일지 (적지 않으면 남은 것 모두)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        result = run_news_tagging(load_settings(find_config_dir()), limit=args.limit)
    except (InvalidSettings, InvalidTags, InvalidPrompt) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_STARTED
    except STOPS as error:
        print(f"{TAG} 시작하지 못함: {error}")
        return NOT_STARTED
    if result.stop_reason is not None:
        _print_stop(result)
        return STOPPED_MIDWAY
    _print_report(result)
    return FINISHED


if __name__ == "__main__":
    sys.exit(main())
