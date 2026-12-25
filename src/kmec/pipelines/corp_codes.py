"""DART의 회사 고유번호 파일을 받아 둔다 (docs/design.md 27번).

    python -m kmec.pipelines.corp_codes            # 파일이 없을 때만 받는다 (요청 한 번)
    python -m kmec.pipelines.corp_codes --again    # 있어도 새로 받아 바꾼다

저장소 폴더에서 실행한다. 인증키는 환경 변수나 저장소 폴더의 .env 파일에서 읽는다 (DART_API_KEY).

- 공시·뉴스 도우미가 한 회사의 공시를 새로 받으려면 그 회사의 고유번호가 있어야 한다. 그 번호가 이 파일에 있다.
- 받은 파일은 자료 폴더(data/)에 받은 그대로 둔다. 저장소에는 올리지 않는다. DB는 읽지도 쓰지도 않는다.
- 회사가 새로 상장되거나 이름이 바뀌면 --again 으로 다시 받는다.

끝나는 값: 0 = 파일이 있음(받았거나 이미 있었음), 2 = 받지 못함.
"""
import argparse
import os
import sys
from collections.abc import Sequence
from datetime import datetime

from kmec.collect.dart import DartClient, DartError
from kmec.collect.http import HttpError
from kmec.domain.corp_codes import InvalidCorpCodes, ListedCompany, listed_companies_in
from kmec.domain.settings import InvalidSettings, MissingSecret, Settings, find_config_dir, load_settings
from kmec.pipelines.collect import make_dart_client
from kmec.pipelines.text_streams import use_utf8_streams

TAG = "[회사 고유번호]"
HAVE_FILE, NO_FILE = 0, 2
COMMAND = "python -m kmec.pipelines.corp_codes"


class CorpCodeFileMissing(RuntimeError):
    """회사 고유번호 파일을 아직 받지 않았다."""


def load_listed_companies(settings: Settings) -> tuple[ListedCompany, ...]:
    """받아 둔 파일에서 상장 회사들을 읽는다. 파일이 없으면 CorpCodeFileMissing."""
    try:
        return listed_companies_in(settings.corp_codes_file.read_bytes())
    except FileNotFoundError:
        raise CorpCodeFileMissing(f"회사 고유번호 파일이 없습니다 ({COMMAND} 로 받습니다)") from None


def fetch_corp_code_file(settings: Settings, client: DartClient) -> tuple[ListedCompany, ...]:
    """파일을 받아, 읽을 수 있는지 본 뒤에 자료 폴더에 둔다. 읽을 수 없는 파일로는 있던 파일을 바꾸지 않는다."""
    received = client.fetch_corp_code_file()
    companies = listed_companies_in(received)
    path = settings.corp_codes_file
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")     # 다 쓴 뒤에 이름을 바꿔, 쓰다 만 파일이 남지 않게 한다
    partial.write_bytes(received)
    os.replace(partial, path)
    return companies


def _file_lines(settings: Settings, companies: Sequence[ListedCompany]) -> list[str]:
    path = settings.corp_codes_file
    saved_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return [f"파일: {path} ({path.stat().st_size:,}바이트, 받은 때 {saved_at})",
            f"종목 코드가 있는 회사 {len(companies):,}곳"]


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="DART의 회사 고유번호 파일을 받아 자료 폴더에 둡니다. 요청은 한 번입니다.")
    parser.add_argument("--again", action="store_true", help="파일이 있어도 새로 받아 바꿉니다")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(find_config_dir())
        if settings.corp_codes_file.is_file() and not args.again:
            print(f"{TAG} 이미 받아 둔 파일이 있어 새로 받지 않았습니다 (새로 받으려면 --again).")
            lines = _file_lines(settings, load_listed_companies(settings))
        else:
            companies = fetch_corp_code_file(settings, make_dart_client(settings))
            print(f"{TAG} DART에 한 번 물어 받았습니다.")
            lines = _file_lines(settings, companies)
    except (InvalidSettings, MissingSecret, DartError, HttpError, InvalidCorpCodes, OSError) as error:
        print(f"{TAG} 받지 못함: {type(error).__name__}: {error}")
        return NO_FILE
    for line in lines:
        print(f"{TAG} {line}")
    return HAVE_FILE


if __name__ == "__main__":
    sys.exit(main())
