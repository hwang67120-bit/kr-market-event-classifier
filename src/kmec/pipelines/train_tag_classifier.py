"""작은 분류 모델을 태그 정답으로 학습하고, 학습에 쓰지 않은 정답으로 잰다 (docs/design.md 31번).

    python -m kmec.pipelines.train_tag_classifier train --features ngram      # 태그 정답 1벌과 2벌로 학습한다
    python -m kmec.pipelines.train_tag_classifier measure --features ngram    # 학습해 둔 모델로 태그 정답 3벌을 잰다

학습용 실행 환경(.venv-train)의 파이썬으로, 저장소 폴더에서 실행한다 (README의 "작은 분류 모델").
정답의 문서가 이 컴퓨터의 DB에 모두 있어야 한다. 하나라도 없으면 멈춘다. DB에는 아무것도 적지 않는다.

- 분류 모델: 제목을 넣으면 상위 태그마다 맞을 것 같은 정도를 점수로 내는 모델. LLM에 묻지 않는다.
- --features: 제목을 숫자 줄로 바꾸는 방식. ngram 은 글자 조각의 무게, vector 는 받아 둔 작은 LLM이 낸 문장 벡터다
  (kmec.train.tag_classifier). vector 는 그래픽카드와 받아 둔 모델이 있어야 한다.
- train: 후보(학습하는 방법 몇 가지)와 기준값(점수가 이 값 이상이면 태그를 붙인다)을 고른 뒤, 고른 것으로 학습 정답
  전부를 학습해 artifacts/tag_classifier/ 에 남긴다. 고를 때는 학습 정답을 뉴스가 나온 날짜별로 묶어, 하루치씩
  번갈아 떼어 두고 나머지 날들로 학습해 떼어 둔 하루치를 잰다(교차 검증). 그렇게 잰 상위 태그 F1이 가장 높은 것을
  고른다. 정답 3벌은 보지 않는다.
- measure: 학습해 둔 모델과 고른 기준값으로 정답 3벌을 잰다. 재는 것과 선(합격선)은 태그 미세 조정(tune_tags)과 같다.
- 결과는 results/<날짜>-tag-classifier/ 에 적는다. 제목은 적지 않고 문서 번호와 붙인 태그만 적는다.

끝나는 값: 0 = 했음, 2 = 하지 못했음.
"""
import argparse
import importlib.metadata
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tag_answers import InvalidTagAnswers
from kmec.domain.tag_classifying import LabeledTitle, in_fixed_order, split_by_day, tags_over
from kmec.domain.tags import InvalidTags, TagSet
from kmec.evaluate.tag_scores import Counts, score_tags
from kmec.pipelines.result_files import save_record
from kmec.pipelines.tag_measuring import (
    MEASURING_ANSWERS,
    PRECISION_LINE,
    RECALL_LINE,
    TRAINING_ANSWERS,
    LoadedAnswers,
    TitledAnswer,
    TitlesNotStored,
    counts_record,
    counts_text,
    load_titled_answers,
    passes_line,
)
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.tune_tags import PLAN, model_cache
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.runs import current_commit
from kmec.train.tag_classifier import (
    FEATURE_KINDS,
    CachedVectors,
    ClassifierLibrariesMissing,
    ClassifierNotSaved,
    HeadPlan,
    TagClassifierTrainer,
)
from kmec.train.tag_tuner import SmallModelNotFetched, TuningLibrariesMissing, open_small_model

TAG = "[태그 분류 모델]"
RESULT_FOLDER = "tag-classifier"                # results/<날짜>-tag-classifier/ 에 적는다
CHOICE_FILE = "chosen.json"                     # 고른 기준값을 모델 옆에 적어 두는 파일
THRESHOLDS = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)   # 견줘 보는 기준값
CURVE_SHARES = (0.25, 0.5)                      # 학습 제목을 이만큼만 썼을 때의 점수도 잰다 (더 모으면 나아질지 보려고)
WARM_UP_TITLE = "처음 한 번"                     # 재기 전에 한 번 넣어 보는 글. 처음 한 번은 느려서 걸린 시간에 넣지 않는다
DONE, NOT_DONE = 0, 2

# 견줘 보는 후보. 값마다 무엇인지는 HeadPlan 에, 왜 이 값들인지는 docs/design.md 31번에 있다.
CANDIDATES: Mapping[str, tuple[HeadPlan, ...]] = {
    "ngram": tuple(HeadPlan("ngram", hidden=0, l2=l2, learning_rate=0.05, steps=1000, seed=0)
                   for l2 in (3e-7, 1e-6, 3e-6)),
    "vector": (HeadPlan("vector", hidden=0, l2=1e-3, learning_rate=0.01, steps=1000, seed=0),
               HeadPlan("vector", hidden=0, l2=1e-2, learning_rate=0.01, steps=1000, seed=0),
               HeadPlan("vector", hidden=256, l2=1e-5, learning_rate=0.001, steps=300, seed=0),
               HeadPlan("vector", hidden=256, l2=1e-4, learning_rate=0.001, steps=300, seed=0)),
}


class FittedModel(Protocol):
    """학습한 분류 모델에게 시키는 일. 진짜는 kmec.train.tag_classifier.TagClassifier 다."""

    def scores(self, titles: Sequence[str]) -> list[dict[str, float]]: ...

    def save(self, folder: Path) -> None: ...


class Trainer(Protocol):
    """분류 모델을 학습하거나 여는 것. 진짜는 kmec.train.tag_classifier.TagClassifierTrainer 다."""

    def fit(self, plan: HeadPlan, titles: Sequence[LabeledTitle]) -> FittedModel: ...

    def load(self, folder: Path) -> FittedModel: ...


OpenTrainer = Callable[[str, TagSet, Settings], Trainer]


def open_trainer(features: str, tag_set: TagSet, settings: Settings) -> Trainer:
    """진짜 학습기. vector 방식이면 받아 둔 작은 LLM을 그래픽카드에 올린다."""
    vector_of = None
    if features == "vector":
        vector_of = CachedVectors(open_small_model(PLAN, tag_set, model_cache(settings)).title_vector)
    return TagClassifierTrainer(tag_set.upper_names, vector_of)


# ── 파일을 두는 곳 ────────────────────────────────────────────────────────────

def classifier_folder(settings: Settings, features: str) -> Path:
    """학습한 분류 모델을 두는 곳. 저장소에 올라가지 않는다."""
    return settings.repo_dir / "artifacts" / "tag_classifier" / features


def result_file(settings: Settings, day: str, features: str, what: str) -> Path:
    """결과를 적는 곳. what은 "train"이나 "measure"."""
    return settings.results_dir / f"{day}-{RESULT_FOLDER}" / f"{features}-{what}.json"


# ── 고르기 ────────────────────────────────────────────────────────────────────

def labeled_titles(titled: Sequence[TitledAnswer]) -> list[LabeledTitle]:
    return [LabeledTitle(item.answer.doc_id, item.document.title, item.document.pub_date,
                         item.answer.required_uppers, item.answer.allowed_uppers) for item in titled]


def held_out_scores(trainer: Trainer, plan: HeadPlan, titles: Sequence[LabeledTitle], *,
                    training_share: float = 1.0) -> dict[str, dict[str, float]]:
    """제목마다, 그 제목을 빼고 학습한 모델이 낸 점수 (문서 번호 → 상위 태그 → 점수).

    하루치를 떼어 두고 나머지 날들로 학습해 떼어 둔 하루치에 점수를 매기는 일을 날짜마다 한다.
    training_share 가 1보다 작으면 나머지 날들의 제목 가운데 그만큼만 골라 학습에 쓴다.
    """
    days = split_by_day(titles)
    scores_by_doc = {}
    for held_out in days:
        training = in_fixed_order([item for day in days if day is not held_out for item in day])
        model = trainer.fit(plan, training[:max(1, round(len(training) * training_share))])
        for item, scores in zip(held_out, model.scores([item.title for item in held_out])):
            scores_by_doc[item.doc_id] = scores
    return scores_by_doc


def counts_at(titled: Sequence[TitledAnswer], scores_by_doc: Mapping[str, Mapping[str, float]],
              threshold: float) -> Counts:
    """그 기준값으로 태그를 붙였을 때 상위 태그의 맞음, 놓침, 틀림."""
    tags_by_doc = {doc_id: tags_over(scores, threshold) for doc_id, scores in scores_by_doc.items()}
    return score_tags([item.answer for item in titled], tags_by_doc).upper


@dataclass(frozen=True, slots=True)
class Tried:
    """후보 하나를 기준값 하나로 잰 것."""
    plan: HeadPlan
    threshold: float
    counts: Counts


def try_candidates(trainer: Trainer, plans: Sequence[HeadPlan], titled: Sequence[TitledAnswer]) -> list[Tried]:
    """후보마다 떼어 둔 묶음의 점수를 내고, 기준값마다 센다."""
    titles = labeled_titles(titled)
    tried = []
    for plan in plans:
        scores_by_doc = held_out_scores(trainer, plan, titles)
        tried += [Tried(plan, threshold, counts_at(titled, scores_by_doc, threshold)) for threshold in THRESHOLDS]
    return tried


def best_tried(tried: Sequence[Tried]) -> Tried:
    """상위 태그 F1이 가장 높은 것. 같으면 앞의 것. F1을 낼 수 없던 것은 0점으로 본다."""
    return max(tried, key=lambda one: one.counts.f1 or 0.0)


def _plan_text(plan: HeadPlan) -> str:
    return f"숨은 층 {plan.hidden}, 누르는 세기 {plan.l2:g}, 고치는 횟수 {plan.steps}"


def _tried_record(one: Tried) -> dict:
    return {"plan": asdict(one.plan), "threshold": one.threshold, "upper": counts_record(one.counts)}


def _conditions(settings: Settings, features: str, loaded: LoadedAnswers, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "answers_files": loaded.file_names, "titles": len(loaded.titled), "features": features,
        "vector_model": {"name": PLAN.base_model, "revision": PLAN.revision} if features == "vector" else None,
        "days": sorted({item.document.pub_date.isoformat() for item in loaded.titled}),
        "thresholds": list(THRESHOLDS), "libraries": {"torch": torch_version},
        "tag_set": {"version": loaded.tag_set.version, "fingerprint": loaded.tag_set.fingerprint},
        "lines": {"recall": RECALL_LINE, "precision": PRECISION_LINE},
    }


# ── 학습 ──────────────────────────────────────────────────────────────────────

def run_training(settings: Settings, features: str, open_trainer: OpenTrainer, *, save: bool = True,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 timer: Callable[[], float] = time.monotonic) -> int:
    """학습 정답으로 후보와 기준값을 고르고, 고른 것으로 전부를 학습해 남긴다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, TRAINING_ANSWERS)
    titles = labeled_titles(loaded.titled)
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(titles)}개 "
          f"(태그가 있는 것 {sum(bool(item.wanted) for item in titles)}개), 방식 {features}, "
          f"날짜 {len({item.day for item in titles})}일")
    trainer = open_trainer(features, loaded.tag_set, settings)
    started = timer()
    tried = try_candidates(trainer, CANDIDATES[features], loaded.titled)
    for plan in CANDIDATES[features]:
        best_of_plan = best_tried([one for one in tried if one.plan == plan])
        print(f"{TAG} 후보({_plan_text(plan)}): 기준값 {best_of_plan.threshold:g}에서 {counts_text(best_of_plan.counts)}")
    chosen = best_tried(tried)
    print(f"{TAG} 고른 것: {_plan_text(chosen.plan)}, 기준값 {chosen.threshold:g}")

    curve = [(share, counts_at(loaded.titled, held_out_scores(trainer, chosen.plan, titles, training_share=share),
                               chosen.threshold)) for share in CURVE_SHARES]
    for share, counts in [*curve, (1.0, chosen.counts)]:
        print(f"{TAG} 나머지 날들의 제목 가운데 {share:.0%}로 학습했을 때: {counts_text(counts)}")

    folder = classifier_folder(settings, features)
    trainer.fit(chosen.plan, titles).save(folder)
    save_record({"plan": asdict(chosen.plan), "threshold": chosen.threshold}, folder / CHOICE_FILE)
    seconds = timer() - started
    print(f"{TAG} 고르고 학습하는 데 {seconds:.0f}초. 모델을 둔 곳: {folder.relative_to(settings.repo_dir).as_posix()}")
    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat(), features, "train")
        save_record({"conditions": _conditions(settings, features, loaded, moment),
                     "titles_tagged": sum(bool(item.wanted) for item in titles),
                     "tried": [_tried_record(one) for one in tried], "chosen": _tried_record(chosen),
                     "learning_curve": [{"training_share": share, "upper": counts_record(counts)}
                                        for share, counts in curve],
                     "seconds": round(seconds, 1)}, path)
        print(f"{TAG} 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return DONE


# ── 재는 정답으로 재기 ───────────────────────────────────────────────────────────

def chosen_threshold(folder: Path) -> float:
    """학습할 때 고른 기준값."""
    if not (folder / CHOICE_FILE).is_file():
        raise ClassifierNotSaved(f"학습해 둔 분류 모델이 없습니다 ({folder}). 먼저 train 을 실행합니다")
    return json.loads((folder / CHOICE_FILE).read_text(encoding="utf-8"))["threshold"]


def run_measurement(settings: Settings, features: str, open_trainer: OpenTrainer, *, save: bool = True,
                    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                    timer: Callable[[], float] = time.monotonic) -> int:
    """학습해 둔 모델로 재는 정답을 잰다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, MEASURING_ANSWERS)
    folder = classifier_folder(settings, features)
    threshold = chosen_threshold(folder)
    model = open_trainer(features, loaded.tag_set, settings).load(folder)
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(loaded.titled)}개, 방식 {features}, 기준값 {threshold:g}")
    model.scores([WARM_UP_TITLE])
    started = timer()
    scores = model.scores([item.document.title for item in loaded.titled])
    seconds = timer() - started
    tags_by_doc = {item.answer.doc_id: tags_over(row, threshold) for item, row in zip(loaded.titled, scores)}
    score = score_tags([item.answer for item in loaded.titled], tags_by_doc)
    passed = passes_line(score.upper)
    print(f"{TAG} 상위 태그 {counts_text(score.upper)}")
    print(f"{TAG} 찾아야 할 제목 {score.titles_to_find}개 중 놓친 제목 {score.titles_missed}개, "
          f"잘못 끌어온 제목 {score.titles_wrong}개 (전체 {score.titles}개)")
    print(f"{TAG} 제목당 {seconds / score.titles * 1000:.1f}밀리초 (1밀리초는 천분의 1초)")
    print(f"{TAG} 선(재현율 {RECALL_LINE:.2f} 이상, 정밀도 {PRECISION_LINE:.2f} 이상): {'넘음' if passed else '넘지 못함'}")
    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat(), features, "measure")
        save_record({"conditions": _conditions(settings, features, loaded, moment), "threshold": threshold,
                     "upper": counts_record(score.upper), "titles": score.titles,
                     "titles_to_find": score.titles_to_find, "titles_missed": score.titles_missed,
                     "titles_wrong": score.titles_wrong, "passes_line": passed, "seconds": round(seconds, 3),
                     "tags": {doc_id: sorted(str(tag) for tag in tags) for doc_id, tags in tags_by_doc.items()}},
                    path)
        print(f"{TAG} 문서별 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return DONE


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.train_tag_classifier",
                                     description="작은 분류 모델을 태그 정답으로 학습하고, 학습에 쓰지 않은 정답으로 잽니다.")
    steps = parser.add_subparsers(dest="step", required=True, metavar="할 일")
    for name, text in (("train", "후보와 기준값을 고르고 학습한다"), ("measure", "학습해 둔 모델로 재는 정답을 잰다")):
        step = steps.add_parser(name, help=text)
        step.add_argument("--features", required=True, choices=FEATURE_KINDS, help="제목을 숫자 줄로 바꾸는 방식")
        step.add_argument("--no-save", action="store_true", help="결과 파일을 적지 않는다")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    run = run_training if args.step == "train" else run_measurement
    try:
        return run(load_settings(find_config_dir()), args.features, open_trainer, save=not args.no_save)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, TitlesNotStored, ClassifierLibrariesMissing,
            ClassifierNotSaved, TuningLibrariesMissing, SmallModelNotFetched) as error:
        print(f"{TAG} 할 수 없음: {error}")
    return NOT_DONE


if __name__ == "__main__":
    sys.exit(main())
