"""고른 설계를 처음 보는 제목으로 한 번 잰다 (docs/design.md 35번).

    python -m kmec.pipelines.measure_tag_design

학습용 실행 환경(.venv-train)의 파이썬으로, 저장소 폴더에서 실행한다. 문장 벡터 모델을 쓰므로 그래픽카드와 받아 둔
모델이 있어야 한다. LLM에는 묻지 않는다. DB에는 아무것도 적지 않는다.

- 재는 정답: 태그 정답 5벌. 학습한 주(1벌, 2벌)와 고른 주(3벌, 4벌)보다 뒤에 나온 뉴스다.
  이 정답으로는 한 번만 잰다. 잰 결과가 이미 있으면 다시 재지 않는다. 이 정답으로 값을 다시 고르지도 않는다.
- 재는 설계: 고르는 자료에서 문을 넘은 하나(CHOSEN). 값은 재기 전에 여기 적어 둔 것을 그대로 쓴다.
- 견주려고 함께 재는 것: LLM에 묻는 방식(compare_tag_methods 가 재어 둔 결과 파일에서 읽는다), 낱말 규칙만,
  분류 모델 하나씩(REFERENCES). 이것들은 고르는 데 쓰지 않는다.
- 판정은 셋이다. 넘음: 재현율과 정밀도가 모두 선보다 0.03 이상 높다. 못 넘음: 하나라도 선보다 0.03 넘게 낮다.
  선 언저리: 그 사이. 이때는 선을 넘었다고도 못 넘었다고도 말하지 않는다.
- 결과는 results/<날짜>-tag-designs/measure.json 에 적는다. 제목은 적지 않고 문서 번호와 붙인 태그만 적는다.
  결과를 볼 수 있는 길은 이 파일을 적는 것 하나다 (적지 않고 숫자만 보는 길을 두지 않았다).

끝나는 값: 0 = 쟀음, 2 = 재지 못했음.
"""
import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tag_answers import InvalidTagAnswers, TagAnswer
from kmec.domain.tag_designs import MEAN, NGRAM, VECTOR, TagDesign, TitleSignals
from kmec.domain.tags import InvalidTags, Tag
from kmec.evaluate.tag_scores import Counts, TagScore, paired_upper_hits, score_tags, upper_counts_by_tag
from kmec.pipelines.choose_tag_design import (
    KIND_NAMES,
    LLM_METHOD,
    RESULT_FOLDER,
    SCORE_MODELS,
    LlmAnswersMissing,
    saved_plan,
    stored_llm_tags,
    title_signals,
)
from kmec.pipelines.result_files import save_record
from kmec.pipelines.tag_measuring import (
    FINAL_ANSWERS,
    PRECISION_LINE,
    RECALL_LINE,
    LoadedAnswers,
    TitlesNotStored,
    counts_record,
    counts_text,
    load_titled_answers,
    passes_line,
)
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.train_tag_classifier import OpenTrainer, open_trainer
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.runs import current_commit
from kmec.train.tag_classifier import ClassifierLibrariesMissing, ClassifierNotSaved
from kmec.train.tag_tuner import SmallModelNotFetched, TuningLibrariesMissing

TAG = "[태그 설계 재기]"
RESULT_NAME = "measure.json"                    # results/<날짜>-tag-designs/measure.json 에 적는다
MEASURED, NOT_MEASURED = 0, 2
CHOSEN = TagDesign(MEAN, 0.2)                   # 고르는 자료에서 문을 넘은 설계와 그 값 (docs/design.md 34번)
# 견주려고 함께 재는 분류 모델 하나씩. 고르는 자료에서 선을 넘은 값이 없어, F1이 가장 높았던 기준값으로 정했다
REFERENCES = (TagDesign(NGRAM, 0.1), TagDesign(VECTOR, 0.5))
# 판정을 가르는 값. 선(재현율 0.90, 정밀도 0.80)에서 0.03 위와 아래다
CLEAR_RECALL, CLEAR_PRECISION = 0.93, 0.83      # 둘 다 이 값 이상이면 넘음
LOW_RECALL, LOW_PRECISION = 0.87, 0.77          # 하나라도 이 값보다 낮으면 못 넘음
OVER, NEAR, UNDER = "over", "near", "under"
VERDICT_NAMES = {OVER: "넘음", NEAR: "선 언저리", UNDER: "못 넘음"}
LLM, WORDS = "llm", "words"                     # 결과 파일에 적는, 견주는 방식의 이름


def verdict_of(counts: Counts) -> str:
    """센 것에 대한 판정. 재현율이나 정밀도를 낼 수 없으면 못 넘은 것이다."""
    recall, precision = counts.recall, counts.precision
    if recall is None or precision is None or recall < LOW_RECALL or precision < LOW_PRECISION:
        return UNDER
    if recall >= CLEAR_RECALL and precision >= CLEAR_PRECISION:
        return OVER
    return NEAR


class AlreadyMeasured(RuntimeError):
    """재는 정답으로 이미 잰 결과가 있다."""


def result_file(settings: Settings, day: str) -> Path:
    return settings.results_dir / f"{day}-{RESULT_FOLDER}" / RESULT_NAME


def _require_not_measured(settings: Settings) -> None:
    kept = sorted(settings.results_dir.glob(f"*-{RESULT_FOLDER}/{RESULT_NAME}"))
    if kept:
        raise AlreadyMeasured(f"이미 잰 결과가 있습니다 ({kept[-1].relative_to(settings.results_dir).as_posix()}). "
                              "재는 정답은 한 번만 씁니다")


# ── 세기 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Measured:
    """방식 하나를 재는 정답에서 센 것."""
    name: str                                   # 결과 파일에 적는 이름
    shown_as: str                               # 실행 화면에 적는 이름
    design: TagDesign | None                    # 분류 모델을 쓰는 설계일 때만
    tags_by_doc: Mapping[str, frozenset[Tag]]   # 문서 번호 → 붙인 상위 태그
    score: TagScore
    by_tag: Mapping[str, Counts]                # 상위 태그의 이름 → 그 태그만 센 것

    @property
    def counts(self) -> Counts:
        return self.score.upper


def _measured(name: str, shown_as: str, design: TagDesign | None, answers: Sequence[TagAnswer],
              tags_by_doc: Mapping[str, frozenset[Tag]]) -> Measured:
    return Measured(name, shown_as, design, tags_by_doc, score_tags(answers, tags_by_doc),
                    upper_counts_by_tag(answers, tags_by_doc))


def measure_design(design: TagDesign, answers: Sequence[TagAnswer],
                   signals: Mapping[str, TitleSignals]) -> Measured:
    """분류 모델을 쓰는 설계 하나를 센다."""
    tags_by_doc = {doc_id: design.tags(of_title) for doc_id, of_title in signals.items()}
    return _measured(f"{design.kind}@{design.threshold:g}", f"{KIND_NAMES[design.kind]} (기준값 {design.threshold:g})",
                     design, answers, tags_by_doc)


def measure_references(answers: Sequence[TagAnswer], signals: Mapping[str, TitleSignals]) -> list[Measured]:
    """견주려고 함께 재는 것들: LLM에 묻는 방식, 낱말 규칙만, 분류 모델 하나씩."""
    llm = {doc_id: of_title.llm_tags for doc_id, of_title in signals.items()}
    words = {doc_id: of_title.word_tags for doc_id, of_title in signals.items()}
    return [_measured(LLM, f"방식 {LLM_METHOD}", None, answers, llm),
            _measured(WORDS, "낱말 규칙만", None, answers, words),
            *(measure_design(design, answers, signals) for design in REFERENCES)]


# ── 적기 ──────────────────────────────────────────────────────────────────────

def _measured_record(one: Measured) -> dict:
    score = one.score
    return {"name": one.name, "design": None if one.design is None else asdict(one.design),
            "upper": counts_record(one.counts), "passes_line": passes_line(one.counts),
            "verdict": verdict_of(one.counts),
            "titles_to_find": score.titles_to_find, "titles_missed": score.titles_missed,
            "titles_wrong": score.titles_wrong,
            "by_tag": {name: counts_record(counts) for name, counts in sorted(one.by_tag.items())},
            "tags": {doc_id: sorted(str(tag) for tag in tags) for doc_id, tags in one.tags_by_doc.items()}}


def _reference_record(one: Measured, chosen: Measured, answers: Sequence[TagAnswer]) -> dict:
    paired = paired_upper_hits(answers, chosen.tags_by_doc, one.tags_by_doc)
    return {**_measured_record(one),
            "paired_with_chosen": {"both": paired.both, "only_chosen": paired.only_first,
                                   "only_this": paired.only_second, "neither": paired.neither}}


def _conditions(settings: Settings, loaded: LoadedAnswers, llm_file: Path, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "answers_files": loaded.file_names, "titles": len(loaded.titled),
        "chosen": asdict(CHOSEN), "references": [asdict(design) for design in REFERENCES],
        "score_models": {name: saved_plan(settings, name) for name in SCORE_MODELS.values()},
        "llm_method": LLM_METHOD, "llm_answers_file": llm_file.relative_to(settings.results_dir).as_posix(),
        "tag_set": {"version": loaded.tag_set.version, "fingerprint": loaded.tag_set.fingerprint,
                    "words_fingerprint": loaded.tag_set.words_fingerprint},
        "lines": {"recall": RECALL_LINE, "precision": PRECISION_LINE},
        "clear": {"recall": CLEAR_RECALL, "precision": CLEAR_PRECISION},
        "low": {"recall": LOW_RECALL, "precision": LOW_PRECISION},
    }


def _print_by_tag(by_tag: Mapping[str, Counts]) -> None:
    for name, counts in sorted(by_tag.items(), key=lambda item: -(item[1].hit + item[1].missed)):
        print(f"{TAG}     {name}: 맞음 {counts.hit}, 놓침 {counts.missed}, 틀림 {counts.wrong}")


def _print_result(chosen: Measured, references: Sequence[Measured], answers: Sequence[TagAnswer]) -> None:
    print(f"{TAG} {chosen.shown_as}: {counts_text(chosen.counts)}")
    print(f"{TAG}   상위 태그마다:")
    _print_by_tag(chosen.by_tag)
    for one in references:
        paired = paired_upper_hits(answers, chosen.tags_by_doc, one.tags_by_doc)
        print(f"{TAG} (견줌) {one.shown_as}: {counts_text(one.counts)} → {VERDICT_NAMES[verdict_of(one.counts)]}")
        print(f"{TAG}   꼭 붙어야 하는 태그를 짝지어 보면: 둘 다 맞힘 {paired.both}, 고른 설계만 {paired.only_first}, "
              f"이 방식만 {paired.only_second}, 둘 다 놓침 {paired.neither}")
    print(f"{TAG} 판정: {VERDICT_NAMES[verdict_of(chosen.counts)]} "
          f"(넘음은 재현율 {CLEAR_RECALL:.2f} 이상이고 정밀도 {CLEAR_PRECISION:.2f} 이상, "
          f"못 넘음은 재현율 {LOW_RECALL:.2f} 미만이거나 정밀도 {LOW_PRECISION:.2f} 미만)")


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def run_measuring(settings: Settings, open_trainer: OpenTrainer, *,
                  now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """고른 설계와 견주는 것들을 재는 정답에서 세어, 결과 파일에 적고 실행 화면에 보인다. 끝나는 값을 돌려준다."""
    _require_not_measured(settings)
    loaded = load_titled_answers(settings, FINAL_ANSWERS)
    answers = [item.answer for item in loaded.titled]
    llm_file, llm_tags = stored_llm_tags(settings, FINAL_ANSWERS[0], loaded.tag_set,
                                         [answer.doc_id for answer in answers])
    signals = title_signals(settings, loaded, open_trainer, llm_tags)
    needed = sum(len(answer.required_uppers) for answer in answers)
    chosen = measure_design(CHOSEN, answers, signals)
    references = measure_references(answers, signals)

    moment = now()
    path = result_file(settings, kst_day(moment).isoformat())
    save_record({"conditions": _conditions(settings, loaded, llm_file, moment), "needed_uppers": needed,
                 "chosen": _measured_record(chosen),
                 "references": [_reference_record(one, chosen, answers) for one in references]}, path)
    print(f"{TAG} 재는 정답 {' + '.join(loaded.file_names)}: 제목 {len(answers)}개, 꼭 붙어야 하는 상위 태그 {needed}개")
    _print_result(chosen, references, answers)
    print(f"{TAG} 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return MEASURED


# ── 명령 ──────────────────────────────────────────────────────────────────────

def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.measure_tag_design",
        description="고른 설계를 태그 정답 5벌로 한 번 잰다. 고를 것이 없어, 아무것도 붙이지 않고 실행한다.")
    parser.parse_args(argv)                     # 모르는 것이 붙으면 여기서 2로 끝난다
    try:
        return run_measuring(load_settings(find_config_dir()), open_trainer)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, TitlesNotStored, LlmAnswersMissing, AlreadyMeasured,
            ClassifierLibrariesMissing, ClassifierNotSaved, TuningLibrariesMissing, SmallModelNotFetched) as error:
        print(f"{TAG} 잴 수 없음: {error}")
    return NOT_MEASURED


if __name__ == "__main__":
    sys.exit(main())
