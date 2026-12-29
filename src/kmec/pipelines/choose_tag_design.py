"""고르는 자료에서, 태그를 붙이는 설계들을 견준다 (docs/design.md 34번).

    python -m kmec.pipelines.choose_tag_design

학습용 실행 환경(.venv-train)의 파이썬으로, 저장소 폴더에서 실행한다. 문장 벡터 모델을 쓰므로 그래픽카드와 받아 둔
모델이 있어야 한다. LLM에는 묻지 않는다. DB에는 아무것도 적지 않는다.

- 고르는 자료: 태그 정답 3벌과 4벌. 학습한 주(1벌, 2벌)의 다음 주 뉴스다. 이미 한 번씩 재는 데 쓴 정답이라,
  여기서 나온 숫자는 고르는 데만 쓰고 성과로 적지 않는다.
- 견주는 설계: kmec.domain.tag_designs. 학습해 둔 분류 모델 둘(ngram-both, vector-both)을 그대로 쓴다.
- LLM에 묻는 방식의 답: compare_tag_methods 가 그 정답을 방식 F로 재어 적어 둔 결과 파일에서 읽는다. 다시 묻지 않는다.
- 고르는 법: 설계마다, 선(재현율 0.90, 정밀도 0.80)을 함께 넘은 값 가운데 상위 태그 F1이 가장 높은 것. 없으면 고르지 않는다.
- 문: 재는 정답을 써 볼 만한지 가르는 것. 둘을 모두 넘어야 한다.
  하나, 고른 값이 고르는 자료 전체에서 문의 값(선보다 조금 높다)을 넘는다.
  둘, 한 벌에서 고른 값이 다른 벌에서도 선을 넘는다(엇갈려 보기. 고른 자료에만 맞는 값이 아닌지 본다).
- 결과는 results/<날짜>-tag-designs/choose.json 에 적는다. 제목은 적지 않고 문서 번호와 붙인 태그만 적는다.

끝나는 값: 0 = 했음, 2 = 하지 못했음.
"""
import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tag_answers import InvalidTagAnswers, TagAnswer
from kmec.domain.tag_designs import (
    DESIGN_KINDS,
    MEAN,
    NGRAM,
    NGRAM_LLM,
    NGRAM_WORDS,
    VECTOR,
    TagDesign,
    TitleSignals,
    upper_only,
)
from kmec.domain.tags import TAG_SEPARATOR, InvalidTags, Tag, TagSet
from kmec.evaluate.tag_scores import Counts, score_tags
from kmec.pipelines.compare_tag_methods import RESULT_FOLDER as METHODS_RESULT_FOLDER
from kmec.pipelines.compare_tag_methods import result_file as methods_result_file
from kmec.pipelines.result_files import save_record
from kmec.pipelines.tag_measuring import (
    CHOOSING_ANSWERS,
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
from kmec.pipelines.train_tag_classifier import (
    BOTH,
    CHOICE_FILE,
    THRESHOLDS,
    OpenTrainer,
    classifier_folder,
    model_name,
    open_trainer,
)
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.runs import current_commit
from kmec.train.tag_classifier import ClassifierLibrariesMissing, ClassifierNotSaved
from kmec.train.tag_tuner import SmallModelNotFetched, TuningLibrariesMissing

TAG = "[태그 설계 고르기]"
RESULT_FOLDER, RESULT_NAME = "tag-designs", "choose.json"   # results/<날짜>-tag-designs/choose.json 에 적는다
DONE, NOT_DONE = 0, 2
GATE_RECALL, GATE_PRECISION = 0.92, 0.83      # 문의 값. 왜 이 값인지는 docs/design.md 34번
UNSURE_FROM = (0.03, 0.05, 0.1)               # 견줘 보는, 애매한 구간이 시작하는 점수
SURE_FROM = (0.15, 0.2, 0.3, 0.5)             # 견줘 보는, 애매한 구간이 끝나는 점수 (그 설계의 기준값)
LLM_METHOD = "F"                              # 애매한 제목을 맡기는 태그 방식 (docs/design.md 24번)
# 점수를 내는 분류 모델: 제목을 숫자 줄로 바꾸는 방식 → 학습해 둔 모델의 이름
SCORE_MODELS = {"ngram": model_name("ngram", BOTH), "vector": model_name("vector", BOTH)}
KIND_NAMES = {NGRAM: "글자 조각 모델만", VECTOR: "문장 벡터 모델만", MEAN: "두 모델의 점수 평균",
              NGRAM_WORDS: "글자 조각 모델 + 낱말 규칙", NGRAM_LLM: f"애매한 제목만 방식 {LLM_METHOD}에 맡김"}


def designs_to_try() -> tuple[TagDesign, ...]:
    """견줘 보는 설계와 값 모두. 재기 전에 정해 둔 것이다."""
    plain = [TagDesign(kind, threshold) for kind in (NGRAM, VECTOR, MEAN, NGRAM_WORDS) for threshold in THRESHOLDS]
    handing = [TagDesign(NGRAM_LLM, sure, unsure) for unsure in UNSURE_FROM for sure in SURE_FROM]
    return (*plain, *handing)


# ── 제목마다 볼 것을 모으기 ───────────────────────────────────────────────────

class LlmAnswersMissing(RuntimeError):
    """LLM에 묻는 방식으로 그 정답을 재어 둔 결과 파일이 없거나, 지금의 태그 묶음과 맞지 않는다."""


def stored_llm_tags(settings: Settings, answers_number: int, tag_set: TagSet,
                    doc_ids: Sequence[str]) -> tuple[Path, dict[str, frozenset[Tag]]]:
    """그 정답을 방식 F로 재어 둔 결과 파일과, 거기 적힌 문서별 상위 태그. 여러 날 쟀으면 가장 새 파일을 읽는다."""
    name = methods_result_file(settings.results_dir, "", answers_number, settings.llm.model,
                               settings.tags.prompt_version, [LLM_METHOD]).name
    files = sorted(settings.results_dir.glob(f"*-{METHODS_RESULT_FOLDER}/{name}"))
    if not files:
        raise LlmAnswersMissing(f"태그 정답 {answers_number}벌을 방식 {LLM_METHOD}로 재어 둔 결과({name})가 없습니다. "
                                f"먼저 compare_tag_methods --answers {answers_number} --methods {LLM_METHOD} 를 실행합니다")
    record = json.loads(files[-1].read_text(encoding="utf-8"))
    stored = record["conditions"]["tag_set"]
    if (stored["fingerprint"], stored["words_fingerprint"]) != (tag_set.fingerprint, tag_set.words_fingerprint):
        raise LlmAnswersMissing(f"{files[-1].name}: 잰 뒤에 태그 묶음이나 낱말이 바뀌었습니다. 다시 잽니다")
    tags_by_doc = record["runs"][0]["tags"]             # 여러 번 잰 파일이면 첫 번째로 잰 것을 쓴다
    not_asked = [doc_id for doc_id in doc_ids if doc_id not in tags_by_doc]
    if not_asked:
        raise LlmAnswersMissing(f"{files[-1].name}: 정답의 문서 {len(not_asked)}개에 대한 답이 없습니다")
    return files[-1], {doc_id: frozenset(Tag(text.split(TAG_SEPARATOR)[0]) for text in tags_by_doc[doc_id])
                       for doc_id in doc_ids}


def _model_scores(settings: Settings, features: str, tag_set: TagSet, open_trainer: OpenTrainer,
                  titles: Sequence[str]) -> list[dict[str, float]]:
    folder = classifier_folder(settings, SCORE_MODELS[features])
    if not folder.is_dir():
        raise ClassifierNotSaved(f"학습해 둔 분류 모델이 없습니다 ({folder}). 먼저 train_tag_classifier train "
                                 f"--features {features} --labels {BOTH} 를 실행합니다")
    return open_trainer(features, tag_set, settings).load(folder).scores(titles)


def title_signals(settings: Settings, loaded: LoadedAnswers, open_trainer: OpenTrainer,
                  llm_tags: Mapping[str, frozenset[Tag]]) -> dict[str, TitleSignals]:
    """정답의 제목마다, 설계들이 보는 것을 모은다 (문서 번호 → 볼 것)."""
    titles = [item.document.title for item in loaded.titled]
    ngram = _model_scores(settings, "ngram", loaded.tag_set, open_trainer, titles)
    vector = _model_scores(settings, "vector", loaded.tag_set, open_trainer, titles)
    return {item.answer.doc_id: TitleSignals(ngram[place], vector[place],
                                             upper_only(loaded.tag_set.tags_named_in(item.document.title)),
                                             llm_tags[item.answer.doc_id])
            for place, item in enumerate(loaded.titled)}


# ── 세기 ──────────────────────────────────────────────────────────────────────

AnswersByNumber = Mapping[int, Sequence[TagAnswer]]     # 정답의 번호 → 그 벌의 정답들


def counts_by_answers(answers: AnswersByNumber, tags_by_doc: Mapping[str, frozenset[Tag]]) -> dict[int, Counts]:
    """정답 한 벌마다 상위 태그의 맞음, 놓침, 틀림을 센다."""
    return {number: score_tags(of_number, tags_by_doc).upper for number, of_number in answers.items()}


def in_all(by_answers: Mapping[int, Counts]) -> Counts:
    """벌마다 센 것을 더한 것. 고르는 자료 전체에서 센 것이다."""
    return sum(by_answers.values(), Counts())


@dataclass(frozen=True, slots=True)
class TriedDesign:
    """설계 하나를 고르는 자료에서 센 것."""
    design: TagDesign
    by_answers: Mapping[int, Counts]     # 정답의 번호 → 그 벌에서 센 것
    handed_over: int                     # LLM에 묻는 방식에 맡긴 제목 수

    @property
    def counts(self) -> Counts:
        return in_all(self.by_answers)


def try_design(design: TagDesign, answers: AnswersByNumber, signals: Mapping[str, TitleSignals]) -> TriedDesign:
    tags_by_doc = {doc_id: design.tags(of_title) for doc_id, of_title in signals.items()}
    handed_over = sum(design.hands_over(of_title) for of_title in signals.values())
    return TriedDesign(design, counts_by_answers(answers, tags_by_doc), handed_over)


# ── 고르기와 문 ───────────────────────────────────────────────────────────────

def _everywhere(one: TriedDesign) -> Counts:
    return one.counts


def _in_answers(number: int) -> Callable[[TriedDesign], Counts]:
    return lambda one: one.by_answers[number]


def best_over_line(tried: Sequence[TriedDesign],
                   counts_of: Callable[[TriedDesign], Counts] = _everywhere) -> TriedDesign | None:
    """선을 함께 넘은 것 가운데 상위 태그 F1이 가장 높은 것. 같으면 앞의 것. 넘은 것이 없으면 None.

    counts_of 는 어디에서 센 것으로 고를지를 정한다. 주지 않으면 고르는 자료 전체다.
    """
    over = [one for one in tried if passes_line(counts_of(one))]
    return max(over, key=lambda one: counts_of(one).f1) if over else None


def passes_gate(counts: Counts) -> bool:
    """문의 값을 넘었는가."""
    return (counts.recall is not None and counts.precision is not None
            and counts.recall >= GATE_RECALL and counts.precision >= GATE_PRECISION)


@dataclass(frozen=True, slots=True)
class CrossCheck:
    """한 벌에서 고른 값을 다른 벌에서 본 것."""
    chosen_on: int
    checked_on: int
    design: TagDesign | None     # chosen_on 벌에서 고른 값. 그 벌에서 선을 넘은 값이 없으면 None
    counts: Counts | None        # 그 값으로 checked_on 벌에서 센 것

    @property
    def holds(self) -> bool:
        """다른 벌에서도 선을 넘었는가."""
        return self.counts is not None and passes_line(self.counts)


def cross_checks(tried: Sequence[TriedDesign], answers_numbers: Sequence[int]) -> list[CrossCheck]:
    """벌마다 그 벌만 보고 값을 고른 뒤, 나머지 벌들에서 센다."""
    checks = []
    for chosen_on in answers_numbers:
        best = best_over_line(tried, _in_answers(chosen_on))
        for checked_on in answers_numbers:
            if checked_on != chosen_on:
                checks.append(CrossCheck(chosen_on, checked_on, best.design if best else None,
                                         best.by_answers[checked_on] if best else None))
    return checks


@dataclass(frozen=True, slots=True)
class Verdict:
    """설계 한 가지에 대한 판단."""
    kind: str
    chosen: TriedDesign | None     # 고르는 자료 전체에서 고른 값. 선을 넘은 값이 없으면 None
    checks: list[CrossCheck]

    @property
    def opens_gate(self) -> bool:
        """재는 정답을 써 볼 만한가."""
        return (self.chosen is not None and passes_gate(self.chosen.counts)
                and all(check.holds for check in self.checks))


def judge(kind: str, tried: Sequence[TriedDesign], answers_numbers: Sequence[int]) -> Verdict:
    of_kind = [one for one in tried if one.design.kind == kind]
    return Verdict(kind, best_over_line(of_kind), cross_checks(of_kind, answers_numbers))


# ── 적기 ──────────────────────────────────────────────────────────────────────

def result_file(settings: Settings, day: str) -> Path:
    return settings.results_dir / f"{day}-{RESULT_FOLDER}" / RESULT_NAME


def _design_text(design: TagDesign) -> str:
    if design.unsure_from is None:
        return f"기준값 {design.threshold:g}"
    return f"애매한 구간 {design.unsure_from:g} ~ {design.threshold:g}"


def _by_answers_record(by_answers: Mapping[int, Counts]) -> dict:
    return {"upper": counts_record(in_all(by_answers)),
            "by_answers": {str(number): counts_record(counts) for number, counts in by_answers.items()}}


def _tried_record(one: TriedDesign) -> dict:
    return {"design": asdict(one.design), **_by_answers_record(one.by_answers), "handed_over": one.handed_over}


def _check_record(check: CrossCheck) -> dict:
    return {"chosen_on": check.chosen_on, "checked_on": check.checked_on,
            "design": None if check.design is None else asdict(check.design),
            "upper": None if check.counts is None else counts_record(check.counts), "holds": check.holds}


def _verdict_record(verdict: Verdict, signals: Mapping[str, TitleSignals]) -> dict:
    chosen = verdict.chosen
    return {"kind": verdict.kind, "chosen": None if chosen is None else _tried_record(chosen),
            "passes_gate": chosen is not None and passes_gate(chosen.counts),
            "cross_checks": [_check_record(check) for check in verdict.checks], "opens_gate": verdict.opens_gate,
            "tags": None if chosen is None else {doc_id: sorted(str(tag) for tag in chosen.design.tags(of_title))
                                                 for doc_id, of_title in signals.items()}}


def _saved_plan(settings: Settings, name: str) -> dict | None:
    """그 분류 모델을 학습할 때 고른 후보. 적어 둔 것이 없으면 None."""
    choice = classifier_folder(settings, name) / CHOICE_FILE
    return json.loads(choice.read_text(encoding="utf-8"))["plan"] if choice.is_file() else None


def _conditions(settings: Settings, loaded: LoadedAnswers, llm_files: Sequence[Path], now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "answers_files": loaded.file_names, "titles": len(loaded.titled),
        "score_models": {name: _saved_plan(settings, name) for name in SCORE_MODELS.values()},
        "llm_method": LLM_METHOD,
        "llm_answers_files": [file.relative_to(settings.results_dir).as_posix() for file in llm_files],
        "thresholds": list(THRESHOLDS), "unsure_from": list(UNSURE_FROM), "sure_from": list(SURE_FROM),
        "tag_set": {"version": loaded.tag_set.version, "fingerprint": loaded.tag_set.fingerprint,
                    "words_fingerprint": loaded.tag_set.words_fingerprint},
        "lines": {"recall": RECALL_LINE, "precision": PRECISION_LINE},
        "gate": {"recall": GATE_RECALL, "precision": GATE_PRECISION},
    }


def _print_verdict(verdict: Verdict, titles: int) -> None:
    name = KIND_NAMES[verdict.kind]
    if verdict.chosen is None:
        print(f"{TAG} {name}: 선을 함께 넘은 값이 없음. 고르지 않음")
        return
    chosen = verdict.chosen
    print(f"{TAG} {name}: {_design_text(chosen.design)}에서 {counts_text(chosen.counts)}")
    if verdict.kind == NGRAM_LLM:
        print(f"{TAG}   방식 {LLM_METHOD}에 맡긴 제목 {chosen.handed_over}개 / {titles}개 ({chosen.handed_over / titles:.0%})")
    for check in verdict.checks:
        seen = "고를 값이 없음" if check.counts is None else f"{_design_text(check.design)} → {counts_text(check.counts)}"
        print(f"{TAG}   {check.chosen_on}벌에서 고른 값을 {check.checked_on}벌에서: {seen}"
              f" ({'선 넘음' if check.holds else '선을 넘지 못함'})")
    print(f"{TAG}   문(재현율 {GATE_RECALL:.2f} 이상, 정밀도 {GATE_PRECISION:.2f} 이상, 엇갈려 보아도 선을 넘음): "
          f"{'넘음' if verdict.opens_gate else '넘지 못함'}")


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def run_choosing(settings: Settings, open_trainer: OpenTrainer, *, save: bool = True,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """고르는 자료에서 설계들을 견주고, 실행 화면과 결과 파일에 적는다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, CHOOSING_ANSWERS)
    answers = {number: [item.answer for item in load_titled_answers(settings, (number,)).titled]
               for number in CHOOSING_ANSWERS}
    llm_files, llm_tags = [], {}
    for number, of_number in answers.items():
        file, tags = stored_llm_tags(settings, number, loaded.tag_set, [answer.doc_id for answer in of_number])
        llm_files.append(file)
        llm_tags.update(tags)
    signals = title_signals(settings, loaded, open_trainer, llm_tags)
    needed = sum(len(item.answer.required_uppers) for item in loaded.titled)
    print(f"{TAG} 고르는 자료 {' + '.join(loaded.file_names)}: 제목 {len(loaded.titled)}개, "
          f"꼭 붙어야 하는 상위 태그 {needed}개. 여기서 나온 숫자는 성과가 아니다")

    baselines = {"words": counts_by_answers(answers, {doc_id: one.word_tags for doc_id, one in signals.items()}),
                 "llm": counts_by_answers(answers, {doc_id: one.llm_tags for doc_id, one in signals.items()})}
    print(f"{TAG} (견줌) 낱말 규칙만: {counts_text(in_all(baselines['words']))}")
    print(f"{TAG} (견줌) 방식 {LLM_METHOD}: {counts_text(in_all(baselines['llm']))}")

    tried = [try_design(design, answers, signals) for design in designs_to_try()]
    verdicts = [judge(kind, tried, CHOOSING_ANSWERS) for kind in DESIGN_KINDS]
    for verdict in verdicts:
        _print_verdict(verdict, len(loaded.titled))
    opened = [KIND_NAMES[verdict.kind] for verdict in verdicts if verdict.opens_gate]
    print(f"{TAG} 문을 넘은 설계: {', '.join(opened) if opened else '없음'}")

    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat())
        save_record({"conditions": _conditions(settings, loaded, llm_files, moment),
                     "needed_uppers": needed,
                     "baselines": {name: _by_answers_record(by_answers) for name, by_answers in baselines.items()},
                     "tried": [_tried_record(one) for one in tried],
                     "verdicts": [_verdict_record(verdict, signals) for verdict in verdicts]}, path)
        print(f"{TAG} 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return DONE


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.choose_tag_design",
                                     description="고르는 자료(태그 정답 3벌과 4벌)에서 태그를 붙이는 설계들을 견줍니다.")
    parser.add_argument("--no-save", action="store_true", help="결과 파일을 적지 않는다")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        return run_choosing(load_settings(find_config_dir()), open_trainer, save=not args.no_save)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, TitlesNotStored, LlmAnswersMissing,
            ClassifierLibrariesMissing, ClassifierNotSaved, TuningLibrariesMissing, SmallModelNotFetched) as error:
        print(f"{TAG} 할 수 없음: {error}")
    return NOT_DONE


if __name__ == "__main__":
    sys.exit(main())
