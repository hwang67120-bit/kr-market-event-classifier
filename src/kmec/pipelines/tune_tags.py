"""작은 모델을 태그 정답으로 미세 조정하고, 학습에 쓰지 않은 정답으로 잰다 (docs/design.md 29번).

    python -m kmec.pipelines.tune_tags fetch                # 바탕이 되는 모델을 받는다 (약 2.9GB, 한 번만)
    python -m kmec.pipelines.tune_tags train                # 태그 정답 1벌과 2벌로 학습한다
    python -m kmec.pipelines.tune_tags measure --epoch 3    # 그 에폭의 어댑터로 태그 정답 3벌을 잰다
    python -m kmec.pipelines.tune_tags measure --untuned    # 미세 조정하지 않은 같은 모델로 태그 정답 3벌을 잰다

학습용 실행 환경(.venv-train)의 파이썬으로, 저장소 폴더에서 실행한다 (README의 "미세 조정").
그래픽카드가 있어야 하고, 정답의 문서가 이 컴퓨터의 DB에 모두 있어야 한다. 하나라도 없으면 멈춘다: 일부만으로
학습하거나 재면 미리 정한 것과 다른 숫자가 나온다. DB에는 아무것도 적지 않는다.
Ollama가 모델을 올려 두고 있으면 그래픽카드 메모리를 나눠 쓰게 되어 느려지거나 멈출 수 있다.

- 미세 조정: 이미 만들어진 모델을 내 자료로 조금 더 학습시키는 것. 어댑터: 그때 학습되는, 모델에 덧붙인 작은 부분.
- train: 정답 1벌과 2벌의 제목 가운데 일부를 떼어 두고 나머지로 학습한다. 에폭(학습 자료를 한 번 다 보는 것)이
  끝날 때마다 떼어 둔 제목으로 재고, 그때의 어댑터를 artifacts/tag_tuning/ 에 남긴다. 떼어 둔 제목의 점수가
  가장 좋은 에폭을 알려 준다. 정답 3벌은 보지 않는다.
- measure: 고른 에폭의 어댑터로 정답 3벌을 잰다. 재는 것과 선(합격선)은 태그 방식 견주기(compare_tag_methods)와 같다:
  상위 태그의 재현율 0.90 이상이고 정밀도 0.80 이상.
- 결과는 results/<날짜>-tag-tuning/ 에 적는다. 제목은 적지 않고 문서 번호와 붙인 태그만 적는다.
- 이것은 둘째 재기다 (docs/design.md 30번). 첫째(29번)는 1벌로 학습해 2벌로 쟀다. 결과 파일과 어댑터 폴더의 이름에
  몇째인지가 들어가, 첫째의 것을 덮어쓰지 않는다.

끝나는 값: 0 = 했음, 2 = 하지 못했음.
"""
import argparse
import hashlib
import importlib.metadata
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from kmec.domain.categories import load_categories
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.tag_answers import InvalidTagAnswers, load_tag_answers
from kmec.domain.tag_tuning import TuningExample, instruction_for, read_answer, split_examples
from kmec.domain.tags import InvalidTags, Tag, TagSet, load_tags
from kmec.evaluate.tag_scores import Counts, TagScore, score_tags
from kmec.pipelines.compare_tag_methods import (
    TitledAnswer,
    TitlesNotStored,
    counts_record,
    counts_text,
    titled_answers,
)
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_traps import model_for_file_name, save_record
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.runs import current_commit
from kmec.train.tag_tuner import (
    SmallModelNotFetched,
    TuningLibrariesMissing,
    TuningPlan,
    fetch_base_model,
    open_small_model,
)

TAG = "[태그 미세 조정]"
RESULT_FOLDER = "tag-tuning"                    # results/<날짜>-tag-tuning/ 에 적는다
ROUND = 2                                       # 몇째 재기인가. 결과 파일과 어댑터 폴더의 이름에 들어간다
TRAINING_ANSWERS, MEASURING_ANSWERS = (1, 2), (3,)   # 학습에 쓰는 태그 정답의 번호들, 재는 데만 쓰는 태그 정답의 번호
HELD_OUT_COUNT = 100                            # 학습에 쓰지 않고 떼어 두는 제목 수 (학습에 쓰는 정답에서)
RECALL_LINE, PRECISION_LINE = 0.90, 0.80        # 선: 상위 태그의 재현율과 정밀도 (docs/design.md 23번과 같음)
DONE, NOT_DONE = 0, 2
LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes")   # 결과에 판을 적어 두는 라이브러리

# 학습하는 방법. 값마다 무엇인지는 TuningPlan 에, 왜 이 값인지는 docs/design.md 29번에 있다.
PLAN = TuningPlan(base_model="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                  rank=16, alpha=32, dropout=0.05, learning_rate=2e-4, epochs=5, batch_size=8, seed=0,
                  max_answer_tokens=24)


class TooFewTitles(RuntimeError):
    """떼어 둘 제목 수가 정답의 제목 수와 맞지 않는다."""


class TitleModel(Protocol):
    """이 명령이 모델에게 시키는 일. 진짜는 kmec.train.tag_tuner.SmallModel 이다."""

    def answer(self, title: str) -> str: ...

    def tune(self, examples: Sequence[TuningExample], after_epoch: Callable[[int, float, float], None]) -> None: ...

    def save_adapter(self, folder: Path) -> None: ...

    def peak_memory_megabytes(self) -> int: ...


OpenModel = Callable[[TuningPlan, TagSet, Path, Path | None], TitleModel]


# ── 파일을 두는 곳 ────────────────────────────────────────────────────────────

def model_cache(settings: Settings) -> Path:
    """받은 모델을 두는 곳. 저장소에 올라가지 않는다."""
    return settings.repo_dir / "artifacts" / "hf" / "hub"


def adapter_folder(settings: Settings, plan: TuningPlan, epoch: int) -> Path:
    """그 에폭의 어댑터를 두는 곳. 저장소에 올라가지 않는다."""
    return (settings.repo_dir / "artifacts" / "tag_tuning" / model_for_file_name(plan.base_model)
            / f"round-{ROUND}" / f"epoch-{epoch}")


def result_file(settings: Settings, day: str, plan: TuningPlan, what: str) -> Path:
    """결과를 적는 곳. what은 "train", "epoch-3", "untuned" 가운데 하나."""
    name = f"{model_for_file_name(plan.base_model)}-round{ROUND}-{what}.json"
    return settings.results_dir / f"{day}-{RESULT_FOLDER}" / name


# ── 정답과 제목 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class LoadedAnswers:
    """태그 정답 한 벌이나 여러 벌과, DB에서 찾은 그 제목들. 정답마다 제목이 있다."""
    files: tuple[Path, ...]
    tag_set: TagSet
    titled: list[TitledAnswer]

    @property
    def file_names(self) -> list[str]:
        return [file.name for file in self.files]


def load_titled_answers(settings: Settings, answers_numbers: Sequence[int]) -> LoadedAnswers:
    """그 번호들의 정답과 제목을 읽어 한데 모은다. 제목이 DB에 없는 정답이 하나라도 있으면 멈춘다."""
    tag_set = load_tags(settings.tags_file)
    categories = load_categories(settings.categories_file)
    files = tuple(settings.tag_answers_file(number) for number in answers_numbers)
    titled: list[TitledAnswer] = []
    for answers_file in files:
        answers = load_tag_answers(answers_file, tag_set, categories).answers
        found = titled_answers(settings.db_file, answers)
        if len(found) < len(answers):
            raise TitlesNotStored(
                f"정답 {answers_file.name}의 {len(answers)}개 가운데 {len(answers) - len(found)}개는 제목이 이 DB에 "
                "없습니다. 있는 것만으로 하면 미리 정한 것과 다른 숫자가 나오므로 하지 않습니다 "
                "(정답을 뽑은 자료가 든 DB에서 실행합니다. docs/design.md 29번)")
        titled += found
    doc_ids = [item.answer.doc_id for item in titled]
    if len(set(doc_ids)) < len(doc_ids):
        raise InvalidTagAnswers(f"같은 문서가 정답 두 벌에 들어 있습니다: {', '.join(file.name for file in files)}")
    return LoadedAnswers(files, tag_set, titled)


# ── 재기 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Measured:
    """제목들을 모델에 물어 정답과 견준 것."""
    tags_by_doc: dict[str, frozenset[Tag]]
    score: TagScore
    unclean_answers: int       # 태그 묶음에 없는 말이 섞여 있던 답의 수 (그 말은 버리고 셌다)
    seconds: float


def measure_titles(model: TitleModel, titled: Sequence[TitledAnswer], tag_set: TagSet,
                   timer: Callable[[], float] = time.monotonic) -> Measured:
    tags_by_doc, unclean_answers = {}, 0
    started = timer()
    for item in titled:
        read = read_answer(model.answer(item.document.title), tag_set)
        tags_by_doc[item.answer.doc_id] = read.tags
        unclean_answers += not read.is_clean
    seconds = timer() - started
    return Measured(tags_by_doc, score_tags([item.answer for item in titled], tags_by_doc), unclean_answers, seconds)


def passes_line(counts: Counts) -> bool:
    """선을 넘었는가. 재현율이나 정밀도를 낼 수 없으면(붙인 것이나 붙어야 할 것이 없으면) 넘지 못한 것이다."""
    return (counts.recall is not None and counts.precision is not None
            and counts.recall >= RECALL_LINE and counts.precision >= PRECISION_LINE)


def best_epoch(f1_by_epoch: Mapping[int, float | None]) -> int:
    """떼어 둔 제목의 상위 태그 F1이 가장 높은 에폭. 같으면 앞의 에폭. F1을 낼 수 없던 에폭은 0점으로 본다."""
    return max(sorted(f1_by_epoch), key=lambda epoch: f1_by_epoch[epoch] or 0.0)


def _measured_record(measured: Measured) -> dict:
    score = measured.score
    return {"upper": counts_record(score.upper), "titles": score.titles, "titles_to_find": score.titles_to_find,
            "titles_missed": score.titles_missed, "titles_wrong": score.titles_wrong,
            "unclean_answers": measured.unclean_answers, "seconds": round(measured.seconds, 2)}


def _library_versions() -> dict[str, str | None]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _conditions(settings: Settings, plan: TuningPlan, loaded: LoadedAnswers, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    instruction = instruction_for(loaded.tag_set)
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "round": ROUND, "answers_files": loaded.file_names, "titles": len(loaded.titled),
        "plan": asdict(plan), "libraries": _library_versions(),
        "tag_set": {"version": loaded.tag_set.version, "fingerprint": loaded.tag_set.fingerprint},
        "instruction_fingerprint": hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:12],
        "lines": {"recall": RECALL_LINE, "precision": PRECISION_LINE},
    }


# ── 학습 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class EpochResult:
    epoch: int
    loss: float            # 학습하는 동안의 평균 손실. 작을수록 모델의 답이 정답에 가깝다
    seconds: float         # 이 에폭을 학습하는 데 걸린 시간
    held_out: Measured     # 떼어 둔 제목으로 잰 것


def _tagged(examples: Sequence[TuningExample]) -> int:
    return sum(bool(example.uppers) for example in examples)


def run_training(settings: Settings, plan: TuningPlan, open_model: OpenModel, *, held_out_count: int,
                 save: bool = True,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """학습에 쓰는 정답으로 학습하고, 에폭마다 떼어 둔 제목으로 잰다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, TRAINING_ANSWERS)
    examples = [TuningExample(item.answer.doc_id, item.document.title, item.answer.required_uppers)
                for item in loaded.titled]
    try:
        training, held_out = split_examples(examples, held_out_count)
    except ValueError as error:
        raise TooFewTitles(str(error)) from None
    held_out_ids = {example.doc_id for example in held_out}
    held_out_titled = [item for item in loaded.titled if item.answer.doc_id in held_out_ids]
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(examples)}개, 모델 {plan.base_model}")
    print(f"{TAG} 학습에 쓸 제목 {len(training)}개 (태그가 있는 것 {_tagged(training)}개), "
          f"떼어 둔 제목 {len(held_out)}개 (태그가 있는 것 {_tagged(held_out)}개)")

    model = open_model(plan, loaded.tag_set, model_cache(settings), None)
    epochs: list[EpochResult] = []

    def after_epoch(epoch: int, loss: float, seconds: float) -> None:
        measured = measure_titles(model, held_out_titled, loaded.tag_set)
        model.save_adapter(adapter_folder(settings, plan, epoch))
        epochs.append(EpochResult(epoch, loss, seconds, measured))
        print(f"{TAG} {epoch}에폭: 손실 {loss:.3f}, 학습 {seconds:.0f}초, 떼어 둔 제목 {counts_text(measured.score.upper)}, "
              f"버린 말이 있던 답 {measured.unclean_answers}개")

    model.tune(training, after_epoch)
    best = best_epoch({result.epoch: result.held_out.score.upper.f1 for result in epochs})
    peak = model.peak_memory_megabytes()
    print(f"{TAG} 떼어 둔 제목의 점수가 가장 좋은 에폭: {best}에폭. 그래픽카드 메모리를 가장 많이 썼을 때 {peak}MiB")
    print(f"{TAG} 어댑터를 둔 곳: {adapter_folder(settings, plan, best).parent.relative_to(settings.repo_dir).as_posix()}")
    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat(), plan, "train")
        save_record({"conditions": _conditions(settings, plan, loaded, moment),
                     "training_titles": len(training), "training_titles_tagged": _tagged(training),
                     "held_out_titles": len(held_out), "held_out_titles_tagged": _tagged(held_out),
                     "held_out_docs": sorted(held_out_ids),
                     "epochs": [{"epoch": result.epoch, "loss": round(result.loss, 4),
                                 "seconds": round(result.seconds, 1), "held_out": _measured_record(result.held_out)}
                                for result in epochs],
                     "best_epoch": best, "peak_memory_megabytes": peak}, path)
        print(f"{TAG} 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return DONE


# ── 재는 정답으로 재기 ───────────────────────────────────────────────────────────

def run_measurement(settings: Settings, plan: TuningPlan, open_model: OpenModel, *, epoch: int | None,
                    save: bool = True,
                    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """재는 정답을 잰다. epoch이 None이면 미세 조정하지 않은 모델로 잰다. 끝나는 값을 돌려준다."""
    loaded = load_titled_answers(settings, MEASURING_ANSWERS)
    name = "미세 조정하지 않은 모델" if epoch is None else f"{epoch}에폭의 어댑터"
    print(f"{TAG} 정답 {' + '.join(loaded.file_names)}: 제목 {len(loaded.titled)}개, 모델 {plan.base_model}, {name}")
    model = open_model(plan, loaded.tag_set, model_cache(settings),
                       None if epoch is None else adapter_folder(settings, plan, epoch))
    model.answer(loaded.titled[0].document.title)   # 처음 한 번은 느리다. 걸린 시간에 넣지 않으려고 먼저 묻는다
    measured = measure_titles(model, loaded.titled, loaded.tag_set)
    score, passed = measured.score, passes_line(measured.score.upper)
    print(f"{TAG} 상위 태그 {counts_text(score.upper)}")
    print(f"{TAG} 찾아야 할 제목 {score.titles_to_find}개 중 놓친 제목 {score.titles_missed}개, "
          f"잘못 끌어온 제목 {score.titles_wrong}개 (전체 {score.titles}개)")
    print(f"{TAG} 제목당 {measured.seconds / score.titles:.2f}초, 버린 말이 있던 답 {measured.unclean_answers}개, "
          f"그래픽카드 메모리를 가장 많이 썼을 때 {model.peak_memory_megabytes()}MiB")
    print(f"{TAG} 선(재현율 {RECALL_LINE:.2f} 이상, 정밀도 {PRECISION_LINE:.2f} 이상): {'넘음' if passed else '넘지 못함'}")
    if save:
        moment = now()
        path = result_file(settings, kst_day(moment).isoformat(), plan,
                           "untuned" if epoch is None else f"epoch-{epoch}")
        save_record({"conditions": _conditions(settings, plan, loaded, moment), "tuned_epoch": epoch,
                     **_measured_record(measured), "passes_line": passed,
                     "peak_memory_megabytes": model.peak_memory_megabytes(),
                     "tags": {doc_id: sorted(str(tag) for tag in tags)
                              for doc_id, tags in measured.tags_by_doc.items()}}, path)
        print(f"{TAG} 문서별 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    return DONE


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _sets(answers_numbers: Sequence[int]) -> str:
    """정답의 번호들을 사람이 읽는 말로. (1, 2) → "1벌과 2벌"."""
    return "과 ".join(f"{number}벌" for number in answers_numbers)


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.tune_tags",
                                     description="작은 모델을 태그 정답으로 미세 조정하고, 학습에 쓰지 않은 정답으로 잽니다.")
    steps = parser.add_subparsers(dest="step", required=True, metavar="할 일")
    steps.add_parser("fetch", help=f"바탕이 되는 모델({PLAN.base_model})을 받는다")
    train = steps.add_parser("train", help=f"태그 정답 {_sets(TRAINING_ANSWERS)}로 학습한다")
    measure = steps.add_parser("measure", help=f"태그 정답 {_sets(MEASURING_ANSWERS)}을 잰다")
    which = measure.add_mutually_exclusive_group(required=True)
    which.add_argument("--epoch", type=int, metavar="에폭", help="이 에폭의 어댑터로 잰다")
    which.add_argument("--untuned", action="store_true", help="미세 조정하지 않은 모델로 잰다")
    for step in (train, measure):
        step.add_argument("--no-save", action="store_true", help="결과 파일을 적지 않는다")
    args = parser.parse_args(argv)
    if args.step == "measure" and args.epoch is not None and not 1 <= args.epoch <= PLAN.epochs:
        parser.error(f"--epoch은 1부터 {PLAN.epochs}까지입니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        if args.step == "fetch":
            print(f"{TAG} 모델을 받아 둔 곳: {fetch_base_model(PLAN, model_cache(settings))}")
            return DONE
        if args.step == "train":
            return run_training(settings, PLAN, open_small_model, held_out_count=HELD_OUT_COUNT,
                                save=not args.no_save)
        return run_measurement(settings, PLAN, open_small_model, epoch=args.epoch, save=not args.no_save)
    except (InvalidSettings, InvalidTags, InvalidTagAnswers, TitlesNotStored, TooFewTitles, TuningLibrariesMissing,
            SmallModelNotFetched) as error:
        print(f"{TAG} 할 수 없음: {error}")
    return NOT_DONE


if __name__ == "__main__":
    sys.exit(main())
