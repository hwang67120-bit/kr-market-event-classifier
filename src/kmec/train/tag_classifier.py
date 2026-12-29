"""작은 분류 모델을 학습하고, 그 모델로 제목의 상위 태그 점수를 낸다 (docs/design.md 31번).

분류 모델은 두 부분이다.

- 제목을 숫자 줄로 바꾸는 부분. 둘 가운데 하나를 쓴다.
  - ngram: 글자 조각의 무게 (kmec.train.title_ngrams). 쓸 조각은 학습 제목에서 고른다.
  - vector: 받아 둔 작은 LLM에 제목을 넣었을 때 마지막 층이 낸 값의 평균 (문장 벡터).
    LLM은 학습하지 않고 그대로 쓴다. 값의 크기는 학습 제목의 평균과 퍼진 정도로 맞춘다.
- 그 숫자 줄에서 상위 태그마다 점수를 내는 부분(머리). 이것만 학습한다.
  숨은 층이 없으면 선형 모델(로지스틱 회귀)이고, 숨은 층을 두면 작은 신경망이다.

점수는 태그마다 따로 낸다 (0에서 1 사이). 제목 하나에 태그가 여러 개 붙을 수도, 하나도 안 붙을 수도 있어서다.

torch 를 쓴다. 학습용 실행 환경(.venv-train)에만 있으므로 함수 안에서 불러온다. 그 라이브러리가 없는 실행 환경에서도
이 모듈을 읽어 들일 수는 있고, 학습하거나 열려 할 때 ClassifierLibrariesMissing 이 난다.
머리의 계산은 그래픽카드 없이 한다. 자료가 천 개쯤이라 몇 초면 끝난다.
"""
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kmec.domain.tag_classifying import LabeledTitle
from kmec.train.title_ngrams import NgramWeights, fit_ngrams

FEATURE_KINDS = ("ngram", "vector")   # 제목을 숫자 줄로 바꾸는 방식의 이름
MODEL_FILE = "classifier.pt"          # 학습한 모델을 적는 파일의 이름
_MIN_SPREAD = 1e-6                    # 퍼진 정도가 0인 자리를 이 값으로 나눈다 (0으로 나누지 않으려고)

TitleVector = Callable[[str], Sequence[float]]   # 제목 하나를 문장 벡터로 바꾸는 것


class ClassifierLibrariesMissing(RuntimeError):
    """학습에 쓰는 라이브러리가 이 실행 환경에 없다."""


class ClassifierNotSaved(RuntimeError):
    """학습해 둔 분류 모델이 없거나, 지금의 태그 묶음과 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class HeadPlan:
    """머리를 어떻게 학습할지. 결과가 달라질 수 있는 값을 모두 여기에 둔다."""
    features: str            # 제목을 숫자 줄로 바꾸는 방식 (FEATURE_KINDS 가운데 하나)
    hidden: int              # 숨은 층의 크기. 0이면 숨은 층이 없는 선형 모델
    l2: float                # 무게가 커지지 않게 누르는 세기. 클수록 학습 자료를 덜 외운다
    learning_rate: float     # 한 번에 얼마나 크게 고칠지
    steps: int               # 학습 자료 전체를 보고 고치는 일을 몇 번 할지
    seed: int                # 머리의 처음 값을 정하는 씨앗. 같으면 같은 값에서 시작한다

    def __post_init__(self) -> None:
        if self.features not in FEATURE_KINDS:
            raise ValueError(f"features는 {FEATURE_KINDS} 가운데 하나입니다: {self.features!r}")


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        raise ClassifierLibrariesMissing(
            "학습에 쓰는 라이브러리(torch)가 없습니다. 학습용 실행 환경(.venv-train)의 파이썬으로 실행합니다") from None
    return torch


class CachedVectors:
    """제목의 문장 벡터를 한 번만 계산해 들고 있는다. 묶음을 바꿔 가며 여러 번 학습해도 같은 제목을 다시 계산하지 않는다."""

    def __init__(self, vector_of: TitleVector) -> None:
        self._vector_of = vector_of
        self._known: dict[str, Sequence[float]] = {}

    def __call__(self, title: str) -> Sequence[float]:
        if title not in self._known:
            self._known[title] = self._vector_of(title)
        return self._known[title]


# ── 제목을 숫자 줄로 바꾸는 부분 ─────────────────────────────────────────────────

class _NgramFeatures:
    """글자 조각의 무게. 제목마다 조각 수만큼 긴 줄이 되고, 그 제목에 없는 조각의 자리는 0이다."""

    def __init__(self, weights: NgramWeights) -> None:
        self._weights = weights

    @classmethod
    def fitted_to(cls, titles: Sequence[str], vector_of: TitleVector | None) -> "_NgramFeatures":
        return cls(fit_ngrams(titles))

    @classmethod
    def from_state(cls, state: dict, vector_of: TitleVector | None) -> "_NgramFeatures":
        return cls(NgramWeights(state["ngrams"], state["rarity"]))

    def state(self) -> dict:
        return {"ngrams": list(self._weights.ngrams), "rarity": list(self._weights.rarity)}

    mostly_zeros = True     # 제목 하나에 든 글자 조각은 백 개 안팎이고, 자리는 수만 개다

    def matrix(self, titles: Sequence[str]) -> Any:
        torch = _torch()
        rows = torch.zeros(len(titles), len(self._weights.ngrams))
        filled = [(number, position, weight) for number, title in enumerate(titles)
                  for position, weight in self._weights.row(title).items()]
        if filled:
            numbers, positions, weights = zip(*filled)
            rows[list(numbers), list(positions)] = torch.tensor(weights)
        return rows


class _VectorFeatures:
    """LLM의 문장 벡터. 자리마다 학습 제목의 평균을 빼고 퍼진 정도로 나눠, 자리끼리 크기를 맞춘다."""

    def __init__(self, vector_of: TitleVector | None, center: Any, spread: Any) -> None:
        if vector_of is None:
            raise ValueError("vector 방식에는 제목을 문장 벡터로 바꾸는 것이 있어야 합니다")
        self._vector_of, self._center, self._spread = vector_of, center, spread

    @classmethod
    def fitted_to(cls, titles: Sequence[str], vector_of: TitleVector | None) -> "_VectorFeatures":
        raw = cls(vector_of, 0.0, 1.0).matrix(titles)
        return cls(vector_of, raw.mean(dim=0), raw.std(dim=0).clamp_min(_MIN_SPREAD))

    @classmethod
    def from_state(cls, state: dict, vector_of: TitleVector | None) -> "_VectorFeatures":
        return cls(vector_of, state["center"], state["spread"])

    def state(self) -> dict:
        return {"center": self._center, "spread": self._spread}

    mostly_zeros = False

    def matrix(self, titles: Sequence[str]) -> Any:
        torch = _torch()
        return (torch.tensor([list(self._vector_of(title)) for title in titles]) - self._center) / self._spread


_FEATURES = {"ngram": _NgramFeatures, "vector": _VectorFeatures}


def _head_output(head: Any, rows: Any) -> Any:
    """머리에 숫자 줄을 넣어 태그마다의 값(0~1 점수로 바꾸기 전)을 낸다.

    rows 가 0이 아닌 칸만 적은 표(sparse)이면 첫 층을 그 칸들만으로 계산한다. 값은 같고, 0을 곱하는 일을 하지 않는다.
    학습 제목이 3천 개를 넘으면 칸의 99% 넘게가 0이다. 학습 제목 3,488개로 잰 것: 한 번 학습하는 데
    모든 칸으로는 63초쯤, 0이 아닌 칸만으로는 18초쯤 (docs/design.md 33번).
    """
    if not rows.is_sparse:
        return head(rows)
    first, rest = head[0], head[1:]
    return rest(_torch().sparse.mm(rows, first.weight.t()) + first.bias)


# ── 머리 ──────────────────────────────────────────────────────────────────────

def _new_head(plan: HeadPlan, width: int, outputs: int) -> Any:
    """아직 학습하지 않은 머리. 처음 값은 plan.seed 로 정해진다."""
    torch = _torch()
    torch.manual_seed(plan.seed)
    if plan.hidden == 0:
        return torch.nn.Sequential(torch.nn.Linear(width, outputs))
    return torch.nn.Sequential(torch.nn.Linear(width, plan.hidden), torch.nn.ReLU(),
                               torch.nn.Linear(plan.hidden, outputs))


class TagClassifier:
    """학습한 분류 모델. TagClassifierTrainer 의 fit 이나 load 로 만든다."""

    def __init__(self, plan: HeadPlan, upper_names: Sequence[str], features: Any, head: Any) -> None:
        self.plan = plan
        self._upper_names, self._features, self._head = tuple(upper_names), features, head

    def scores(self, titles: Sequence[str]) -> list[dict[str, float]]:
        """제목마다, 상위 태그 이름 → 그 태그가 맞을 것 같은 정도(0에서 1 사이)."""
        if not titles:
            return []
        torch = _torch()
        self._head.eval()
        with torch.no_grad():
            rows = torch.sigmoid(self._head(self._features.matrix(titles)))
        return [dict(zip(self._upper_names, row)) for row in rows.tolist()]

    def save(self, folder: Path) -> None:
        """이 모델을 그 폴더에 적는다. 문장 벡터를 내는 LLM은 적지 않는다."""
        folder.mkdir(parents=True, exist_ok=True)
        _torch().save({"plan": asdict(self.plan), "upper_names": list(self._upper_names),
                       "features": self._features.state(), "head": self._head.state_dict()}, folder / MODEL_FILE)


class TagClassifierTrainer:
    """분류 모델을 학습하거나, 학습해 둔 것을 연다.

    vector_of 는 vector 방식에만 쓴다: 제목 하나를 문장 벡터로 바꾸는 것.
    """

    def __init__(self, upper_names: Sequence[str], vector_of: TitleVector | None = None) -> None:
        self._upper_names, self._vector_of = tuple(upper_names), vector_of

    def fit(self, plan: HeadPlan, titles: Sequence[LabeledTitle]) -> TagClassifier:
        """그 제목들로 학습한다. 붙어도 되고 안 붙어도 되는 태그의 자리는 맞고 틀림을 따지지 않는다."""
        torch = _torch()
        features = _FEATURES[plan.features].fitted_to([item.title for item in titles], self._vector_of)
        rows = features.matrix([item.title for item in titles])
        width = rows.shape[1]
        if features.mostly_zeros:
            rows = rows.to_sparse()
        wanted = torch.tensor([[float(name in item.wanted) for name in self._upper_names] for item in titles])
        counted = torch.tensor([[float(name not in item.either) for name in self._upper_names] for item in titles])
        head = _new_head(plan, width, len(self._upper_names))
        weights = [values for values in head.parameters() if values.dim() > 1]   # 누르는 것은 무게뿐이고 치우침 값은 누르지 않는다
        optimizer = torch.optim.Adam(head.parameters(), lr=plan.learning_rate)
        head.train()
        for _ in range(plan.steps):
            # 손실: 자리마다(제목 × 태그) 점수가 정답에서 얼마나 먼지. 따지는 자리만 평균한다
            far = torch.nn.functional.binary_cross_entropy_with_logits(_head_output(head, rows), wanted,
                                                                       reduction="none")
            loss = (far * counted).sum() / counted.sum() + plan.l2 * sum((values ** 2).sum() for values in weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return TagClassifier(plan, self._upper_names, features, head)

    def load(self, folder: Path) -> TagClassifier:
        """그 폴더에 적어 둔 모델을 연다."""
        torch = _torch()
        if not (folder / MODEL_FILE).is_file():
            raise ClassifierNotSaved(f"학습해 둔 분류 모델이 없습니다: {folder / MODEL_FILE}")
        saved = torch.load(folder / MODEL_FILE, weights_only=True)   # weights_only: 숫자와 글자만 읽고 코드는 실행하지 않는다
        if tuple(saved["upper_names"]) != self._upper_names:
            raise ClassifierNotSaved("학습한 뒤에 태그 묶음의 상위 태그가 바뀌었습니다. 다시 학습합니다")
        plan = HeadPlan(**saved["plan"])
        features = _FEATURES[plan.features].from_state(saved["features"], self._vector_of)
        head = _new_head(plan, saved["head"]["0.weight"].shape[1], len(self._upper_names))
        head.load_state_dict(saved["head"])
        return TagClassifier(plan, self._upper_names, features, head)
