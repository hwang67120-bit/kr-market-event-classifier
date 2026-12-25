"""회사 고유번호 파일을 받아 두는 명령. 인터넷을 쓰지 않는다. DART는 가짜가 대신한다.

아래 회사와 번호는 모두 지어낸 것이다.
"""
import shutil
from pathlib import Path

import pytest
from fake_dart import API_KEY, FakeDart, FakeDartFile, corp_code_file

from kmec.collect.dart import DartAuthError, DartClient
from kmec.collect.http import HttpError, Throttle
from kmec.domain.corp_codes import InvalidCorpCodes
from kmec.domain.settings import load_settings
from kmec.pipelines import corp_codes as command
from kmec.pipelines.corp_codes import (
    HAVE_FILE,
    NO_FILE,
    CorpCodeFileMissing,
    fetch_corp_code_file,
    load_listed_companies,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ZIP_FILE = corp_code_file(("00000001", "가나전자", "000001"), ("00000002", "비상장회사", ""),
                          ("00000003", "다라화학", "000003"))
OTHER_ZIP_FILE = corp_code_file(("00000009", "마바건설", "000009"))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


def client_giving(*outcomes) -> tuple[DartClient, FakeDartFile]:
    file_source = FakeDartFile(*outcomes)
    client = DartClient(API_KEY, throttle=Throttle(0), attempts=1, fetch=FakeDart(), fetch_file=file_source,
                        sleep=lambda seconds: None)
    return client, file_source


@pytest.fixture
def dart(monkeypatch):
    """명령이 만드는 DART 수집기를, 정해 둔 것을 주는 가짜로 바꾼다. 줄 것은 시험이 채운다."""
    outcomes: list = []
    made: list[FakeDartFile] = []

    def make(settings):
        client, file_source = client_giving(*outcomes)
        made.append(file_source)
        return client

    monkeypatch.setattr(command, "make_dart_client", make)
    return outcomes, made


# ── 받아서 두기 ───────────────────────────────────────────────────────────────

def test_the_received_file_is_kept_unchanged_in_the_data_folder(settings):
    client, file_source = client_giving(ZIP_FILE)

    companies = fetch_corp_code_file(settings, client)

    assert settings.corp_codes_file.read_bytes() == ZIP_FILE
    assert [company.name for company in companies] == ["가나전자", "다라화학"]
    assert len(file_source.calls) == 1
    assert [path.name for path in settings.data_dir.iterdir()] == ["dart_corp_codes.zip"]   # 쓰다 만 파일이 없다


def test_a_file_that_cannot_be_read_does_not_replace_the_one_that_was_there(settings):
    fetch_corp_code_file(settings, client_giving(ZIP_FILE)[0])

    with pytest.raises(InvalidCorpCodes):
        fetch_corp_code_file(settings, client_giving(b"PK not really a zip")[0])

    assert settings.corp_codes_file.read_bytes() == ZIP_FILE
    assert [path.name for path in settings.data_dir.iterdir()] == ["dart_corp_codes.zip"]


def test_a_failed_fetch_creates_nothing(settings):
    with pytest.raises(HttpError):
        fetch_corp_code_file(settings, client_giving(HttpError("연결 실패", retryable=True))[0])

    assert not settings.data_dir.exists()


def test_the_kept_file_is_read_back(settings):
    fetch_corp_code_file(settings, client_giving(ZIP_FILE)[0])

    assert [company.corp_code for company in load_listed_companies(settings)] == ["00000001", "00000003"]


def test_reading_before_fetching_says_which_command_fetches_it(settings):
    with pytest.raises(CorpCodeFileMissing, match="python -m kmec.pipelines.corp_codes"):
        load_listed_companies(settings)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_the_command_fetches_once_and_reports_the_file(repo, settings, dart, capsys):
    outcomes, made = dart
    outcomes.append(ZIP_FILE)

    assert command.main([]) == HAVE_FILE

    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == "[회사 고유번호] DART에 한 번 물어 받았습니다."
    assert shown[1].startswith(f"[회사 고유번호] 파일: {settings.corp_codes_file} ({len(ZIP_FILE):,}바이트, 받은 때 ")
    assert shown[2] == "[회사 고유번호] 종목 코드가 있는 회사 2곳"
    assert len(made) == 1 and len(made[0].calls) == 1
    assert API_KEY not in "\n".join(shown)
    assert not settings.db_file.exists()                                  # DB는 만들지 않는다


def test_the_command_does_not_fetch_again_when_the_file_is_there(repo, settings, dart, capsys):
    outcomes, made = dart
    outcomes.append(ZIP_FILE)
    command.main([])
    capsys.readouterr()

    assert command.main([]) == HAVE_FILE

    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == "[회사 고유번호] 이미 받아 둔 파일이 있어 새로 받지 않았습니다 (새로 받으려면 --again)."
    assert shown[2] == "[회사 고유번호] 종목 코드가 있는 회사 2곳"
    assert len(made) == 1                                                 # 두 번째에는 수집기를 만들지도 않았다


def test_the_command_fetches_again_only_when_asked(repo, settings, dart, capsys):
    outcomes, made = dart
    outcomes.append(ZIP_FILE)
    command.main([])
    outcomes[:] = [OTHER_ZIP_FILE]

    assert command.main(["--again"]) == HAVE_FILE

    assert settings.corp_codes_file.read_bytes() == OTHER_ZIP_FILE
    assert capsys.readouterr().out.splitlines()[-1] == "[회사 고유번호] 종목 코드가 있는 회사 1곳"


@pytest.mark.parametrize("outcome, said", [
    (DartAuthError("DART 010: 회사 고유번호 파일을 받지 못했습니다", status="010"), "DartAuthError"),
    (HttpError("연결 실패", retryable=True), "HttpError"),
    (b"PK not really a zip", "InvalidCorpCodes"),
])
def test_the_command_says_why_it_could_not_fetch_and_ends_with_two(repo, settings, dart, capsys, outcome, said):
    outcomes, _ = dart
    outcomes.append(outcome)

    assert command.main([]) == NO_FILE

    shown = capsys.readouterr().out
    assert shown.startswith(f"[회사 고유번호] 받지 못함: {said}: ") and len(shown.splitlines()) == 1
    assert not settings.corp_codes_file.exists()


def test_the_command_without_the_dart_key_says_so_and_asks_nothing(repo, settings, capsys):
    assert command.main([]) == NO_FILE

    shown = capsys.readouterr().out
    assert shown.startswith("[회사 고유번호] 받지 못함: MissingSecret: ") and "DART_API_KEY" in shown
    assert not settings.data_dir.exists()


def test_a_kept_file_that_cannot_be_read_is_reported_not_replaced(repo, settings, dart, capsys):
    settings.corp_codes_file.parent.mkdir(parents=True)
    settings.corp_codes_file.write_bytes(b"broken")
    _, made = dart

    assert command.main([]) == NO_FILE

    assert "[회사 고유번호] 받지 못함: InvalidCorpCodes: " in capsys.readouterr().out
    assert settings.corp_codes_file.read_bytes() == b"broken" and made == []


def test_the_command_ends_with_zero_when_the_file_is_there_and_two_when_not():
    assert (HAVE_FILE, NO_FILE) == (0, 2)
