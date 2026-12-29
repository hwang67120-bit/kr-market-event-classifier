"""태그 설계를 고르고 재는 명령의 시험이 함께 쓰는 가짜: 분류 모델, 학습기를 여는 함수, 재어 둔 LLM 답 파일."""
import json
from pathlib import Path

from kmec.domain.tags import load_tags
from kmec.pipelines.compare_tag_methods import result_file as methods_result_file


class FakeModel:
    """정해 둔 점수를 내는 분류 모델. scores 는 (제목 → 상위 태그의 이름 → 점수)이고, 적지 않은 태그는 0점이다."""

    def __init__(self, scores: dict, upper_names):
        self._scores, self.upper_names = scores, upper_names

    def scores(self, titles):
        return [{name: self._scores.get(title, {}).get(name, 0.0) for name in self.upper_names} for title in titles]


class ScoreOpener:
    """학습기를 여는 함수의 가짜. 어느 방식으로 열어 어느 폴더의 모델을 읽었는지 적어 둔다.

    scores_by_features 는 (제목을 숫자 줄로 바꾸는 방식 → FakeModel 이 내는 점수).
    """

    def __init__(self, scores_by_features: dict):
        self.scores_by_features = scores_by_features
        self.loaded: list[tuple[str, str]] = []

    def __call__(self, features, tag_set, settings):
        opener = self

        class Trainer:
            def load(self, folder):
                opener.loaded.append((features, folder.name))
                return FakeModel(opener.scores_by_features[features], tag_set.upper_names)

        return Trainer()


def write_llm_answers(settings, day: str, number: int, runs: list[dict], tag_set=None) -> Path:
    """LLM에 묻는 방식으로 재어 둔 결과 파일을 흉내 낸다. runs 는 잰 차례대로의 (문서 → 태그 글들)."""
    tag_set = tag_set or load_tags(settings.tags_file)
    path = methods_result_file(settings.results_dir, day, number, settings.llm.model,
                               settings.tags.prompt_version, ["F"])
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"conditions": {"tag_set": {"fingerprint": tag_set.fingerprint,
                                         "words_fingerprint": tag_set.words_fingerprint}},
              "runs": [{"method": "F", "tags": {document.doc_id: names for document, names in run.items()}}
                       for run in runs]}
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path
