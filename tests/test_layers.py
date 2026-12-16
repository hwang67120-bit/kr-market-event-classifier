"""계층이 정해진 방향으로만 부르는지 검사한다 (docs/plan.md 14번).

domain <- store <- collect, label, train, evaluate <- pipelines <- serve
아래 계층이 위 계층을 부르면 이 시험이 실패한다.
"""
import ast
from pathlib import Path

PKG = "kmec"
SRC = Path(__file__).resolve().parents[1] / "src" / PKG

# 계층 -> 부를 수 있는 다른 계층
ALLOWED = {
    "domain": set(),
    "store": {"domain"},
    "collect": {"domain", "store"},
    "label": {"domain", "store"},
    "train": {"domain", "store"},
    "evaluate": {"domain", "store"},
    "pipelines": {"domain", "store", "collect", "label", "train", "evaluate"},
    # 화면의 단추가 실행 묶음(pipelines)을 부른다. 거꾸로는 부르지 않는다.
    "serve": {"domain", "store", "collect", "label", "train", "evaluate", "pipelines"},
}


def imported_layers(path: Path, src: Path = SRC) -> set[str]:
    """파일 하나가 부르는 kmec 계층 이름을 돌려준다."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # 이 파일이 속한 패키지. 예: src/kmec/store/db.py -> ("kmec", "store")
    package = (PKG,) + path.relative_to(src).parts[:-1]
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # from . import x, from ..store import y
                keep = len(package) - (node.level - 1)
                if keep < 1:
                    continue
                base = ".".join(package[:keep])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            names.append(module)
            names += [f"{module}.{alias.name}" for alias in node.names]
    found = set()
    for name in names:
        parts = name.split(".")
        if len(parts) > 1 and parts[0] == PKG and parts[1] in ALLOWED:
            found.add(parts[1])
    return found


def find_violations(src: Path = SRC) -> list[str]:
    violations = []
    for layer, allowed in ALLOWED.items():
        for path in sorted((src / layer).rglob("*.py")):
            for target in sorted(imported_layers(path, src) - allowed - {layer}):
                violations.append(f"{path.relative_to(src).as_posix()}: {layer} -> {target}")
    return violations


def test_every_layer_exists():
    missing = [layer for layer in ALLOWED if not (SRC / layer / "__init__.py").is_file()]
    assert not missing, f"계층 폴더가 없습니다: {missing}"


def test_no_unlisted_layer():
    """새 계층을 만들면 ALLOWED와 문서에 먼저 올려야 한다."""
    found = {p.name for p in SRC.iterdir() if p.is_dir() and p.name != "__pycache__"}
    extra = sorted(found - set(ALLOWED))
    assert not extra, f"ALLOWED에 없는 계층이 있습니다: {extra}"


def test_layers_call_in_one_direction():
    violations = find_violations()
    assert not violations, "계층이 거꾸로 부릅니다:\n" + "\n".join(violations)
