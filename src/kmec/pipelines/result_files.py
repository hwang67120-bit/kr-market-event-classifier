"""재는 명령들이 함께 쓰는 것: 결과를 파일에 적기, 모델 이름을 파일 이름에 쓸 수 있게 바꾸기.

명령 하나(theme_traps)에 들어 있던 것을 여러 명령이 가져다 써서 따로 두었다 (docs/design.md 32번).
"""
import json
import re
from pathlib import Path

_NOT_FOR_FILE_NAME = re.compile(r"[^a-z0-9.\-]+")


def model_for_file_name(model: str) -> str:
    """모델 이름을 파일 이름에 쓸 수 있는 글자로 바꾼다. 예: qwen2.5:latest → qwen2.5-latest"""
    return _NOT_FOR_FILE_NAME.sub("-", model.lower())


def save_record(record: dict, path: Path) -> None:
    """결과를 적는다. 같은 날 같은 조건으로 다시 재면 그 파일을 새 결과로 바꾼다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
