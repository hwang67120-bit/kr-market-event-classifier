"""작은 분류 모델을 학습하고, 학습에 쓰지 않은 태그 정답으로 잰다 (docs/design.md 31번, 33번).

    python -m kmec.pipelines.train_tag_classifier train --features ngram      # 태그 정답 1벌과 2벌로 학습한다
    python -m kmec.pipelines.train_tag_classifier measure --features ngram    # 학습해 둔 모델로 태그 정답 3벌을 잰다
    python -m kmec.pipelines.train_tag_classifier train --features ngram --labels auto              # 자동 라벨로 학습
    python -m kmec.pipelines.train_tag_classifier measure --features ngram --labels auto --answers 4   # 4벌을 잰다

학습용 실행 환경(.venv-train)의 파이썬으로, 저장소 폴더에서 실행한다 (README의 "작은 분류 모델").
정답의 문서가 이 컴퓨터의 DB에 모두 있어야 한다. 하나라도 없으면 멈춘다. DB에는 아무것도 적지 않는다.

- 분류 모델: 제목을 넣으면 상위 태그마다 맞을 것 같은 정도를 점수로 내는 모델. LLM에 묻지 않는다.
- --features: 제목을 숫자 줄로 바꾸는 방식. ngram 은 글자 조각의 무게, vector 는 받아 둔 작은 LLM이 낸 문장 벡터다
  (kmec.train.tag_classifier). vector 는 그래픽카드와 받아 둔 모델이 있어야 한다.
- --labels: 학습에 쓰는 라벨. answers 는 사람이 매긴 학습 정답(1벌과 2벌)만, auto 는 자동 라벨만, both 는 둘 다.
  자동 라벨: 태그 방식 F(낱말 규칙과 LLM 물음)가 tag_news 로 DB에 붙여 둔 태그. 여기서는 읽기만 한다.
  자동 라벨을 쓸 때는 재는 데만 쓰는 정답(3벌, 4벌)의 제목과 글이 같은 제목을 학습에서 빼고, 같은 제목은 하나만 쓴다.
  both 에서는 학습 정답이 있는 제목에는 그 정답을 쓴다.
- train: 후보(학습하는 방법 몇 가지)와 기준값(점수가 이 값 이상이면 태그를 붙인다)을 고른 뒤, 고른 것으로 학습 정답
  전부를 학습해 artifacts/tag_classifier/ 에 남긴다. 고를 때는 학습 정답을 뉴스가 나온 날짜별로 묶어, 하루치씩
  번갈아 떼어 두고 나머지 날들의 학습 제목으로 학습해 떼어 둔 하루치를 잰다(교차 검증). 그렇게 잰 상위 태그 F1이
  가장 높은 것을 고른다. 자동 라벨로 학습할 때도 고르는 데는 사람이 매긴 학습 정답만 쓴다. 재는 정답은 보지 않는다.
- measure: 학습해 둔 모델과 고른 기준값으로 재는 정답(--answers, 기본 3벌)을 잰다. 선(합격선)은 tune_tags 와 같다.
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
from kmec.domain.tag_classifying import (
    LabeledTitle,
    in_fixed_order,
    one_per_title,
    split_by_day,
    tags_over,
    title_key,
    without_titles,
)
from kmec.domain.tags import InvalidTags, TagSet
from kmec.evaluate.tag_scores import Counts, score_tags
from kmec.label.tag_llm import tagger_name
from kmec.pipelines.result_files import save_record
from kmec.pipelines.row_text import NEWS_SOURCE
from kmec.pipelines.tag_measuring import (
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
from kmec.store.db import open_for_reading
from kmec.store.news_tags import iter_tagged_documents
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
ANSWERS, AUTO, BOTH = "answers", "auto", "both"
LABEL_KINDS = (ANSWERS, AUTO, BOTH)             # 학습에 쓰는 라벨: 학습 정답만, 자동 라벨만, 둘 다
AUTO_LABEL_METHOD = "F"                         # 자동 라벨을 붙인 태그 방식 (docs/design.md 24번)
HELD_BACK_ANSWERS = (3, 4)                      # 재는 데만 쓰는 태그 정답. 이 제목들은 자동 라벨로도 학습하지 않는다
MEASURED_BY_DEFAULT = 3                         # --answers 를 주지 않으면 재는 정답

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

def model_name(features: str, labels: str = ANSWERS) -> str:
    """분류 모델 하나의 이름. 폴더와 결과 파일의 이름에 쓴다. 예: ngram, ngram-auto, vector-both

    학습 정답만 쓴 모델은 처음부터 있던 것이라 이름에 라벨을 붙이지 않는다.
    """
    return features if labels == ANSWERS else f"{features}-{labels}"


def classifier_folder(settings: Settings, name: str) -> Path:
    """학습한 분류 모델을 두는 곳. 저장소에 올라가지 않는다. name 은 model_name 이 지은 이름."""
    return settings.repo_dir / "artifacts" / "tag_classifier" / name


def result_file(settings: Settings, day: str, name: str, what: str) -> Path:
    """결과를 적는 곳. what은 "train"이나 "measure-<재는 정답의 번호>"."""
    return settings.results_dir / f"{day}-{RESULT_FOLDER}" / f"{name}-{what}.json"


# ── 학습에 쓰는 제목 ──────────────────────────────────────────────────────────

class AutoLabelsMissing(RuntimeError):
    """자동 라벨이 이 컴퓨터의 DB에 없다."""


def auto_labeler(settings: Settings, tag_set: TagSet) -> str:
    """자동 라벨을 붙인 쪽의 이름. tag_news 가 방식 F로 붙일 때 적는 이름과 같다."""
    return tagger_name(settings.llm.model, settings.tags.prompt_version, AUTO_LABEL_METHOD, tag_set)


def auto_labeled_titles(settings: Settings, tag_set: TagSet) -> list[LabeledTitle]:
    """방식 F가 태그를 붙여 둔 뉴스 제목. 붙여 보았는데 0개였던 제목도 들어 있다(태그가 없는 제목도 배워야 한다)."""
    labeler = auto_labeler(settings, tag_set)
    if not settings.db_file.is_file():
        raise AutoLabelsMissing(f"DB가 없습니다: {settings.db_file}")
    conn = open_for_reading(settings.db_file)
    try:
        tagged = list(iter_tagged_documents(conn, NEWS_SOURCE, labeler))
    finally:
        conn.close()
    if not tagged:
        raise AutoLabelsMissing(f"이 DB에는 {labeler} 가 붙인 태그가 없습니다. "
                                f'설정의 [tags] method 를 "{AUTO_LABEL_METHOD}"로 두고 tag_news 를 먼저 실행합니다')
    return [LabeledTitle(document.doc_id, document.title, document.pub_date,
                         frozenset(tag.upper for tag in tags), frozenset()) for document, tags in tagged]


def taught_titles(labels: str, judged: Sequence[LabeledTitle], auto: Sequence[LabeledTitle],
                  held_back: Sequence[str]) -> list[LabeledTitle]:
    """학습에 쓰는 제목. judged 는 학습 정답, auto 는 자동 라벨, held_back 은 재는 데만 쓰는 정답의 제목.

    학습 정답만 쓰면 정답 그대로다. 자동 라벨을 쓰면 재는 데만 쓰는 제목과 글이 같은 것을 빼고, 글이 같은 제목은
    하나만 남긴다. 둘 다 쓰면 학습 정답을 앞에 두어, 정답이 있는 제목에는 사람이 매긴 정답이 남는다.
    """
    if labels == ANSWERS:
        return list(judged)
    pool = [*judged, *auto] if labels == BOTH else list(auto)
    return one_per_title(without_titles(pool, {title_key(title) for title in held_back}))


def _taught(settings: Settings, labels: str, judged: Sequence[LabeledTitle], tag_set: TagSet) -> list[LabeledTitle]:
    if labels == ANSWERS:
        return taught_titles(labels, judged, [], [])
    held_back = [item.document.title for item in load_titled_answers(settings, HELD_BACK_ANSWERS).titled]
    return taught_titles(labels, judged, auto_labeled_titles(settings, tag_set), held_back)


# ── 고르기 ────────────────────────────────────────────────────────────────────

def labeled_titles(titled: Sequence[TitledAnswer]) -> list[LabeledTitle]:
    return [LabeledTitle(item.answer.doc_id, item.document.title, item.document.pub_date,
                         item.answer.required_uppers, item.answer.allowed_uppers) for item in titled]


def held_out_scores(trainer: Trainer, plan: HeadPlan, judged: Sequence[LabeledTitle],
                    taught: Sequence[LabeledTitle] | None = None, *,
                    training_share: float = 1.0) -> dict[str, dict[str, float]]:
    """학습 정답의 제목마다, 그 제목을 보지 않고 학습한 모델이 낸 점수 (문서 번호 → 상위 태그 → 점수).

    학습 정답의 하루치를 떼어 두고, 학습 제목(taught. 주지 않으면 학습 정답 자신) 가운데 다른 날의 것으로 학습해
    떼어 둔 하루치에 점수를 매기는 일을 날짜마다 한다. 떼어 둔 제목과 글이 같은 제목은 다른 날의 것이어도 뺀다.
    training_share 가 1보다 작으면 그렇게 남은 학습 제목 가운데 그만큼만 골라 쓴다.
    """
    taught = judged if taught is None else taught
    scores_by_doc = {}
    for held_out in split_by_day(judged):
        day, held_out_keys = held_out[0].day, {title_key(item.title) for item in held_out}
        training = in_fixed_order([item for item in taught
                                   if item.day != day and title_key(item.title) not in held_out_keys])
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


def try_candidates(trainer: Trainer, plans: Sequence[HeadPlan], titled: Sequence[TitledAnswer],
                   taught: Sequence[LabeledTitle] | None = None) -> list[Tried]:
    """후보마다 떼어 둔 묶음의 점수를 내고, 기준값마다 센다. taught 는 학습 제목(주지 않으면 학습 정답 자신)."""
    judged = labeled_titles(titled)
    tried = []
    for plan in plans:
        scores_by_doc = held_out_scores(trainer, plan, judged, taught)
        tried += [Tried(plan, threshold, counts_at(titled, scores_by_doc, threshold)) for threshold in THRESHOLDS]
    return tried


def best_tried(tried: Sequence[Tried]) -> Tried:
    """상위 태그 F1이 가장 높은 것. 같으면 앞의 것. F1을 낼 수 없던 것은 0점으로 본다."""
    return max(tried, key=lambda one: one.counts.f1 or 0.0)


def _plan_text(plan: HeadPlan) -> str:
    return f"숨은 층 {plan.hidden}, 누르는 세기 {plan.l2:g}, 고치는 횟수 {plan.steps}"


def _tried_record(one: Tried) -> dict:
    return {"plan": asdict(one.plan), "threshold": one.threshold, "upper": counts_record(one.counts)}


def _conditions(settings: Settings, features: str, labels: str, loaded: LoadedAnswers, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "answers_files": loaded.file_names, "titles": len(loaded.titled), "features": features, "labels": labels,
        "auto_labeler": None if labels == ANSWERS else auto_labeler(settings, loaded.tag_set),
        "vector_model": {"name": PLAN.base_model, "revision": PLAN.revision} if features == "vector" else None,
        "days": sorted({item.document.pub_date.isoformat() for item in loaded.titled}),
        "thresholds": list(THRESHOLDS), "libraries": {"torch": torch_version},
        "tag_set": {"version": loaded.tag_set.version, "fingerprint": loaded.tag_set.fingerprint},
        "lines": {"recall": RECALL_LINE, "precision": PRECISION_LINE},
    }


# ── 학습 ──────────────────────────────────────────────────────────────────────

def run_training(settings: Settings, features: str, open_trainer: OpenTrainer, *, labels: str = ANSWERS,
                 save: bool = True, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 timer: Callable[[], float] = time.monotonic) -> int:
    """학습 정답으로 후보와 기준값을 고르고, 고른 것으로 학습 제목 전부를 학습해 남긴다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, TRAINING_ANSWERS)
    titles = labeled_titles(loaded.titled)
    taught = _taught(settings, labels, titles, loaded.tag_set)
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(titles)}개 "
          f"(태그가 있는 것 {sum(bool(item.wanted) for item in titles)}개), 방식 {features}, "
          f"날짜 {len({item.day for item in titles})}일")
    if labels != ANSWERS:
        print(f"{TAG} 학습에 쓰는 라벨 {labels}: 제목 {len(taught)}개 "
              f"(태그가 있는 것 {sum(bool(item.wanted) for item in taught)}개). 고르는 데는 위의 정답만 쓴다")
    trainer = open_trainer(features, loaded.tag_set, settings)
    started = timer()
    tried = try_candidates(trainer, CANDIDATES[features], loaded.titled, taught)
    for plan in CANDIDATES[features]:
        best_of_plan = best_tried([one for one in tried if one.plan == plan])
        print(f"{TAG} 후보({_plan_text(plan)}): 기준값 {best_of_plan.threshold:g}에서 {counts_text(best_of_plan.counts)}")
    chosen = best_tried(tried)
    print(f"{TAG} 고른 것: {_plan_text(chosen.plan)}, 기준값 {chosen.threshold:g}")

    curve = [(share, counts_at(loaded.titled,
                               held_out_scores(trainer, chosen.plan, titles, taught, training_share=share),
                               chosen.threshold)) for share in CURVE_SHARES]
    for share, counts in [*curve, (1.0, chosen.counts)]:
        print(f"{TAG} 나머지 날들의 제목 가운데 {share:.0%}로 학습했을 때: {counts_text(counts)}")

    name = model_name(features, labels)
    folder = classifier_folder(settings, name)
    trainer.fit(chosen.plan, taught).save(folder)
    save_record({"plan": asdict(chosen.plan), "threshold": chosen.threshold}, folder / CHOICE_FILE)
    seconds = timer() - started
    print(f"{TAG} 고르고 학습하는 데 {seconds:.0f}초. 모델을 둔 곳: {folder.relative_to(settings.repo_dir).as_posix()}")
    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat(), name, "train")
        save_record({"conditions": _conditions(settings, features, labels, loaded, moment),
                     "titles_tagged": sum(bool(item.wanted) for item in titles),
                     "taught_titles": len(taught), "taught_titles_tagged": sum(bool(item.wanted) for item in taught),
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


def run_measurement(settings: Settings, features: str, open_trainer: OpenTrainer, *, labels: str = ANSWERS,
                    answers_number: int = MEASURED_BY_DEFAULT, save: bool = True,
                    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                    timer: Callable[[], float] = time.monotonic) -> int:
    """학습해 둔 모델로 재는 정답 한 벌을 잰다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, (answers_number,))
    name = model_name(features, labels)
    folder = classifier_folder(settings, name)
    threshold = chosen_threshold(folder)
    model = open_trainer(features, loaded.tag_set, settings).load(folder)
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(loaded.titled)}개, 모델 {name}, 기준값 {threshold:g}")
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
        path = result_file(settings, kst_day(moment).isoformat(), name, f"measure-{answers_number}")
        save_record({"conditions": _conditions(settings, features, labels, loaded, moment), "threshold": threshold,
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
                                     description="작은 분류 모델을 학습하고, 학습에 쓰지 않은 태그 정답으로 잽니다.")
    steps = parser.add_subparsers(dest="step", required=True, metavar="할 일")
    for name, text in (("train", "후보와 기준값을 고르고 학습한다"), ("measure", "학습해 둔 모델로 재는 정답을 잰다")):
        step = steps.add_parser(name, help=text)
        step.add_argument("--features", required=True, choices=FEATURE_KINDS, help="제목을 숫자 줄로 바꾸는 방식")
        step.add_argument("--labels", choices=LABEL_KINDS, default=ANSWERS,
                          help="학습에 쓰는 라벨. answers=학습 정답만(기본), auto=자동 라벨만, both=둘 다")
        step.add_argument("--no-save", action="store_true", help="결과 파일을 적지 않는다")
        if name == "measure":
            step.add_argument("--answers", type=int, choices=HELD_BACK_ANSWERS, default=MEASURED_BY_DEFAULT,
                              help=f"재는 태그 정답의 번호 (기본 {MEASURED_BY_DEFAULT})")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        if args.step == "train":
            return run_training(settings, args.features, open_trainer, labels=args.labels, save=not args.no_save)
        return run_measurement(settings, args.features, open_trainer, labels=args.labels,
                               answers_number=args.answers, save=not args.no_save)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, TitlesNotStored, AutoLabelsMissing,
            ClassifierLibrariesMissing, ClassifierNotSaved, TuningLibrariesMissing, SmallModelNotFetched) as error:
        print(f"{TAG} 할 수 없음: {error}")
    return NOT_DONE


if __name__ == "__main__":
    sys.exit(main())
