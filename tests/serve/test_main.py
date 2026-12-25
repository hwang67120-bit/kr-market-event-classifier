"""실행 화면을 띄우는 명령의 시험. 화면을 실제로 띄우지는 않는다."""
import shutil
from pathlib import Path

import pytest

from kmec.serve import __main__ as serve_command

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def started(tmp_path, monkeypatch):
    """화면을 띄우는 대신, 어떤 주소로 띄우려 했는지 적어 둔다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    calls = []
    monkeypatch.setattr(serve_command.uvicorn, "run",
                        lambda app, **options: calls.append({"app": app, **options}))
    return calls


def test_screen_opens_to_this_computer_only_by_default(started, capsys):
    assert serve_command.main([]) == 0
    assert (started[0]["host"], started[0]["port"]) == ("127.0.0.1", 8000)
    assert capsys.readouterr().out.splitlines() == ["실행 화면: http://127.0.0.1:8000   (끄려면 Ctrl+C)"]


def test_lan_option_opens_the_screen_to_other_computers(started, capsys):
    serve_command.main(["--lan", "--port", "8080"])
    assert (started[0]["host"], started[0]["port"]) == ("0.0.0.0", 8080)
    assert "다른 컴퓨터에서는: http://<이 컴퓨터의 주소>:8080" in capsys.readouterr().out


def test_the_screen_app_is_what_gets_served(started):
    serve_command.main([])
    routes = {route.path for route in started[0]["app"].routes}
    assert {"/", "/api/helper"} <= routes and "/admin" not in routes
