"""올리면 안 되는 파일이 저장소에 들어오지 않았는지 검사한다 (docs/plan.md 9번).

받은 원본, DB, 모델 파일, 비밀 값이 커밋 대상에 있으면 이 시험이 실패한다.
"""
import fnmatch
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_DIRS = ("data/", "artifacts/", ".venv/")
FORBIDDEN_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key",
    "*.db", "*.sqlite", "*.sqlite3", "*.zip", "*.parquet",
    "*.safetensors", "*.gguf", "*.onnx", "*.pt", "*.pth", "*.bin",
)
ALLOWED_FILES = {".env.example"}
MUST_IGNORE = ("data/", "artifacts/", ".env", ".venv/", "configs/local.toml")


def tracked_files() -> list[str]:
    """git이 관리하는 파일 목록 (커밋된 것과 커밋 대상에 올린 것)."""
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [name for name in out.decode("utf-8").split("\0") if name]


def forbidden(files: list[str]) -> list[str]:
    bad = []
    for name in files:
        base = name.rsplit("/", 1)[-1]
        if name in ALLOWED_FILES:
            continue
        if name.startswith(FORBIDDEN_DIRS) or any(
            fnmatch.fnmatch(base, pattern) for pattern in FORBIDDEN_PATTERNS
        ):
            bad.append(name)
    return bad


def test_no_forbidden_file_is_tracked():
    bad = forbidden(tracked_files())
    assert not bad, "올리면 안 되는 파일이 저장소에 있습니다:\n" + "\n".join(bad)


def test_gitignore_blocks_data_and_secrets():
    lines = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    missing = [entry for entry in MUST_IGNORE if entry not in lines]
    assert not missing, f".gitignore에 빠진 항목: {missing}"


def test_env_example_has_no_values():
    """.env.example에는 이름만 있고 비밀 값이 없어야 한다."""
    filled = []
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip() and key != "OLLAMA_URL":
            filled.append(key)
    assert not filled, f".env.example에 값이 채워져 있습니다: {filled}"
