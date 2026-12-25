"""태그를 붙이는 방식들을 같은 정답으로 견주어 잰다 (docs/design.md 23번, 24번).

    python -m kmec.pipelines.compare_tag_methods
    python -m kmec.pipelines.compare_tag_methods --methods CD --repeat 1 --limit 50
    python -m kmec.pipelines.compare_tag_methods --events

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 하고, 정답의 문서가 이 컴퓨터의 DB에 있어야 한다.
LLM에 묻지 않는 방식(E)만 잴 때는 Ollama가 없어도 된다. 방식은 A~F 가운데 고른다 (--methods).
다른 재는 명령과 동시에 돌리지 않는다. Ollama가 한 번에 하나씩 답해서 걸린 시간이 달라진다.

- 정답: configs/tag_answers_<번호>.toml. 실제 뉴스 제목에 태그와 사건의 종류를 매겨 둔 것이다.
- 방식마다 정한 횟수(--repeat, 기본 2)만큼 처음부터 다시 잰다. 잴 때마다 모델을 내렸다 올린다.
  두 번 잰 결과가 같은 제목의 비율도 적는다.
- 재는 것: 상위 태그와 세부 태그의 정밀도·재현율·F1, 놓친 제목 수, 잘못 끌어온 제목 수, 제목당 시간과 물은 횟수.
  전체 가운데 몇 건이 맞았는지(정확도)는 재지 않는다 (kmec.evaluate.tag_scores).
- --events 를 주면 사건의 종류(범주)를 붙이는 LLM 라벨러도 같은 제목으로 잰다.
- 결과는 results/<날짜>-tag-methods/ 에 적는다. 제목은 적지 않고 문서 번호와 붙인 태그만 적는다.
- DB에는 태그를 적지 않는다. 뉴스에 태그를 붙여 저장하는 것은 tag_news 가 한다.

끝나는 값: 0 = 쟀음, 2 = 재지 못했음.
"""
import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from kmec.domain.categories import CategorySet, load_categories
from kmec.domain.document import Document
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tag_answers import InvalidTagAnswers, TagAnswer, load_tag_answers
from kmec.domain.tags import TAG_METHODS, InvalidTags, Tag, TagSet, load_tags
from kmec.evaluate.tag_scores import Counts, TagScore, same_answer_share, score_tags
from kmec.label.llm import InvalidPrompt
from kmec.label.ollama_client import FIXED_SEED, THINKS_BEFORE_ANSWERING
from kmec.label.tag_llm import METHOD_NAMES, NewsTagger, TagPrompt, asks_model, load_tag_prompt
from kmec.pipelines.label_llm import STOPS, make_llm_client, make_llm_labeler, require_model
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_traps import model_for_file_name, save_record
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.db import connect, get_document
from kmec.store.runs import current_commit

TAG = "[태그 방식 견주기]"
RESULT_FOLDER = "tag-methods"   # results/<날짜>-tag-methods/ 에 적는다
DEFAULT_ANSWERS = 1
DEFAULT_REPEAT = 2
MEASURED, NOT_MEASURED = 0, 2


class TitlesNotStored(RuntimeError):
    """정답의 문서가 이 컴퓨터의 DB에 없다."""


@dataclass(frozen=True, slots=True)
class TitledAnswer:
    """정답 하나와, DB에서 찾은 그 문서."""
    answer: TagAnswer
    document: Document


def titled_answers(db_file: Path, answers: Sequence[TagAnswer]) -> list[TitledAnswer]:
    """정답의 문서를 DB에서 찾는다. DB에 없는 문서의 정답은 뺀다."""
    if not db_file.is_file():
        raise TitlesNotStored(f"DB가 없습니다: {db_file}")
    conn = connect(db_file)
    try:
        found = [(answer, get_document(conn, answer.doc_id)) for answer in answers]
    finally:
        conn.close()
    titled = [TitledAnswer(answer, document) for answer, document in found if document is not None]
    if not titled:
        raise TitlesNotStored("이 컴퓨터의 DB에는 정답의 문서가 하나도 없습니다 (제목을 받은 컴퓨터에서 실행합니다)")
    return titled


# ── 태그 재기 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class MethodRun:
    """한 방식으로 정답의 제목을 처음부터 끝까지 한 번 잰 것."""
    method: str
    tags_by_doc: dict[str, frozenset[Tag]]
    score: TagScore
    seconds: float
    questions: int
    unread_answers: int


def measure_method(tagger: NewsTagger, titled: Sequence[TitledAnswer],
                   timer: Callable[[], float] = time.monotonic) -> MethodRun:
    # 모델을 메모리에 올리는 시간이 재는 데 들어가지 않게, 재기 전에 한 번 먼저 묻는다.
    tagger.tag(titled[0].document.title)
    tags_by_doc, questions, unread_answers = {}, 0, 0
    started = timer()
    for item in titled:
        result = tagger.tag(item.document.title)
        tags_by_doc[item.answer.doc_id] = result.tags
        questions += result.questions
        unread_answers += result.unread_answers
    seconds = timer() - started
    score = score_tags([item.answer for item in titled], tags_by_doc)
    return MethodRun(tagger.method, tags_by_doc, score, seconds, questions, unread_answers)


def _share(value: float | None) -> str:
    return "없음" if value is None else f"{value:.2f}"


def _counts_text(counts: Counts) -> str:
    return (f"정밀도 {_share(counts.precision)}, 재현율 {_share(counts.recall)}, F1 {_share(counts.f1)} "
            f"(맞음 {counts.hit}, 놓침 {counts.missed}, 틀림 {counts.wrong})")


def _print_method(runs: Sequence[MethodRun]) -> None:
    first = runs[0]
    titles = first.score.titles
    print(f"{TAG} 방식 {first.method} ({METHOD_NAMES[first.method]})")
    for number, run in enumerate(runs, start=1):
        score = run.score
        print(f"{TAG}   {number}번째: 상위 태그 {_counts_text(score.upper)}")
        print(f"{TAG}           세부 태그 {_counts_text(score.detail)}")
        print(f"{TAG}           찾아야 할 제목 {score.titles_to_find}개 중 놓친 제목 {score.titles_missed}개, "
              f"잘못 끌어온 제목 {score.titles_wrong}개 (전체 {titles}개)")
        print(f"{TAG}           제목당 {run.seconds / titles:.2f}초, 물은 횟수 {run.questions / titles:.2f}번, "
              f"읽지 못한 답 {run.unread_answers}개")
    if len(runs) > 1:
        same = same_answer_share(runs[0].tags_by_doc, runs[1].tags_by_doc)
        print(f"{TAG}   두 번 잰 결과가 같은 제목: {same:.1%}")


def _counts_record(counts: Counts) -> dict:
    return {"hit": counts.hit, "missed": counts.missed, "wrong": counts.wrong,
            "precision": counts.precision, "recall": counts.recall, "f1": counts.f1}


def _run_record(run: MethodRun) -> dict:
    score = run.score
    return {
        "method": run.method, "seconds": round(run.seconds, 2), "questions": run.questions,
        "unread_answers": run.unread_answers,
        "upper": _counts_record(score.upper), "detail": _counts_record(score.detail),
        "titles": score.titles, "titles_to_find": score.titles_to_find,
        "titles_missed": score.titles_missed, "titles_wrong": score.titles_wrong,
        "tags": {doc_id: sorted(str(tag) for tag in tags) for doc_id, tags in run.tags_by_doc.items()},
    }


# ── 사건의 종류 재기 ──────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class EventRun:
    """사건의 종류(범주)를 붙이는 LLM 라벨러를 정답의 제목으로 한 번 잰 것."""
    labeler: str
    category_by_doc: dict[str, str]
    right: int                        # 맞다고 보는 사건의 종류 가운데 하나를 붙인 제목 수
    by_category: dict[str, Counts]    # 범주마다 센 것. 대표 정답이 그 범주인 제목을 찾았는가


def measure_events(settings: Settings, categories: CategorySet, titled: Sequence[TitledAnswer]) -> EventRun:
    labeler = make_llm_labeler(settings, categories)
    require_model(labeler.client)
    category_by_doc = {item.answer.doc_id: labeler.label(item.document).category for item in titled}
    by_category: dict[str, Counts] = {}
    for item in titled:
        given, events = category_by_doc[item.answer.doc_id], item.answer.events
        expected = events[0]
        if given in events:
            # 대표가 아닌 답으로 맞았으면, 대표 범주를 찾은 것으로 센다
            by_category[expected] = by_category.get(expected, Counts()) + Counts(hit=1)
        else:
            by_category[expected] = by_category.get(expected, Counts()) + Counts(missed=1)
            by_category[given] = by_category.get(given, Counts()) + Counts(wrong=1)
    right = sum(category_by_doc[item.answer.doc_id] in item.answer.events for item in titled)
    return EventRun(labeler.labeler, category_by_doc, right, by_category)


def _print_events(run: EventRun, categories: CategorySet, titles: int) -> None:
    print(f"{TAG} 사건의 종류 (라벨러 {run.labeler}): {titles}개 중 {run.right}개 맞음")
    for key in (*categories.keys, *sorted(set(run.by_category) - set(categories.keys))):
        counts = run.by_category.get(key)
        if counts is not None:
            name = categories.get(key).name if key in categories else "답을 읽지 못함"
            print(f"{TAG}   {name}: {_counts_text(counts)}")


def _event_record(run: EventRun) -> dict:
    return {"labeler": run.labeler, "right": run.right,
            "by_category": {key: _counts_record(counts) for key, counts in run.by_category.items()},
            "categories": run.category_by_doc}


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def result_file(results_dir: Path, day: str, answers_number: int, model: str, prompt_version: int,
                methods: Sequence[str]) -> Path:
    name = f"answers{answers_number}-{model_for_file_name(model)}-p{prompt_version}-{''.join(methods)}.json"
    return results_dir / f"{day}-{RESULT_FOLDER}" / name


def _conditions(settings: Settings, answers_file: Path, titled: Sequence[TitledAnswer], missing: int,
                model_digest: str | None, prompt: TagPrompt, tag_set: TagSet, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    llm = settings.llm
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "answers_file": answers_file.name, "titles": len(titled), "documents_not_in_db": missing,
        "model": llm.model, "model_digest": model_digest, "num_ctx": llm.num_ctx,
        "max_output_tokens": llm.max_output_tokens, "seed": FIXED_SEED, "think": THINKS_BEFORE_ANSWERING,
        "first_question": llm.first_question,
        "tag_prompt": {"version": prompt.version, "fingerprint": prompt.fingerprint},
        "tag_set": {"version": tag_set.version, "fingerprint": tag_set.fingerprint,
                    "words_fingerprint": tag_set.words_fingerprint},
    }


def run_comparison(settings: Settings, *, answers_number: int, methods: Sequence[str], repeat: int,
                   limit: int | None, with_events: bool, save: bool,
                   now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """고른 방식들을 재고, 실행 화면에 적고, 끝나는 값을 돌려준다. LLM 쪽 문제는 STOPS로 올린다."""
    tag_set = load_tags(settings.tags_file)
    categories = load_categories(settings.categories_file)
    answers_file = settings.tag_answers_file(answers_number)
    answers = load_tag_answers(answers_file, tag_set, categories).answers
    titled = titled_answers(settings.db_file, answers)
    missing = len(answers) - len(titled)
    titled = titled[:limit]
    prompt = load_tag_prompt(settings.tag_prompt_file, settings.tags.prompt_version)
    # LLM에 묻지 않는 방식만 잰다면 Ollama를 찾지 않는다.
    needs_model = with_events or any(asks_model(method) for method in methods)
    model_digest = require_model(make_llm_client(settings.llm)) if needs_model else None

    to_find = Counter(upper for item in titled for upper in item.answer.required_uppers)
    print(f"{TAG} 정답 {answers_file.name}: 제목 {len(titled)}개 (DB에 없어 뺀 것 {missing}개), "
          f"모델 {settings.llm.model}, 태그 붙이기 프롬프트 {prompt.version}판")
    print(f"{TAG} 꼭 붙어야 하는 상위 태그별 제목 수: "
          + ", ".join(f"{upper} {to_find[upper]}" for upper in tag_set.upper_names))

    runs_by_method: dict[str, list[MethodRun]] = {}
    for method in methods:
        # 잴 때마다 새로 만든다. 처음 물을 때 모델을 내렸다 올려서, 앞에서 잰 것이 뒤에 잰 것에 끼어들지 않는다.
        runs_by_method[method] = [
            measure_method(NewsTagger(make_llm_client(settings.llm), prompt, tag_set, method), titled)
            for _ in range(repeat)]
        _print_method(runs_by_method[method])
    event_run = measure_events(settings, categories, titled) if with_events else None
    if event_run is not None:
        _print_events(event_run, categories, len(titled))

    if save:
        moment = now()
        path = result_file(settings.results_dir, kst_day(moment).isoformat(), answers_number,
                           settings.llm.model, prompt.version, methods)
        record = {"conditions": _conditions(settings, answers_file, titled, missing, model_digest, prompt,
                                            tag_set, moment),
                  "runs": [_run_record(run) for runs in runs_by_method.values() for run in runs]}
        if event_run is not None:
            record["events"] = _event_record(event_run)
        save_record(record, path)
        print(f"{TAG} 문서별 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return MEASURED


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.compare_tag_methods",
                                     description="태그를 붙이는 방식들을 같은 정답으로 견주어 잽니다.")
    parser.add_argument("--answers", type=int, default=DEFAULT_ANSWERS, metavar="번호",
                        help=f"태그 정답의 번호 (configs/tag_answers_<번호>.toml, 기본 {DEFAULT_ANSWERS})")
    parser.add_argument("--methods", default="".join(TAG_METHODS), metavar="방식",
                        help=f"잴 방식을 붙여 적는다 (기본 {''.join(TAG_METHODS)})")
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT,
                        help=f"방식마다 처음부터 몇 번 잴지 (기본 {DEFAULT_REPEAT})")
    parser.add_argument("--limit", type=int, default=None, help="정답의 앞에서 몇 개만 잴지 (적지 않으면 모두)")
    parser.add_argument("--events", action="store_true", help="사건의 종류를 붙이는 LLM 라벨러도 잰다")
    parser.add_argument("--no-save", action="store_true", help="결과 파일을 적지 않는다")
    args = parser.parse_args(argv)
    if not args.methods or set(args.methods) - set(TAG_METHODS) or len(set(args.methods)) != len(args.methods):
        parser.error(f"--methods에는 {''.join(TAG_METHODS)} 가운데 고른 것을 한 번씩 적습니다")
    if args.repeat < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeat와 --limit은 1 이상이어야 합니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        return run_comparison(settings, answers_number=args.answers, methods=list(args.methods),
                              repeat=args.repeat, limit=args.limit, with_events=args.events,
                              save=not args.no_save)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, InvalidPrompt, TitlesNotStored) as error:
        print(f"{TAG} 잴 수 없음: {error}")
    except STOPS as error:
        print(f"{TAG} 멈춤: {error}")
    return NOT_MEASURED


if __name__ == "__main__":
    sys.exit(main())
