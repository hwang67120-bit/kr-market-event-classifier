"""실행 화면을 띄운다.

    scripts/ui.bat [--lan] [--port 8000]         # 윈도우
    bash scripts/ui.sh [--lan] [--port 8000]     # 리눅스

저장소 폴더에서 실행한다. 끄려면 Ctrl+C.
"""
import argparse
import sys
from collections.abc import Sequence

import uvicorn

from kmec.domain.settings import find_config_dir, load_settings
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.serve.app import create_app

THIS_COMPUTER_ONLY = "127.0.0.1"
EVERY_NETWORK = "0.0.0.0"
DEFAULT_PORT = 8000


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(prog="python -m kmec.serve", description="실행 화면을 띄웁니다.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"포트 (기본 {DEFAULT_PORT})")
    parser.add_argument("--lan", action="store_true",
                        help="집 안의 다른 컴퓨터에서도 열 수 있게 합니다 (기본은 이 컴퓨터에서만)")
    args = parser.parse_args(argv)

    settings = load_settings(find_config_dir())
    # flush: 글을 파일로 받을 때도 서버가 뜨기 전에 주소가 찍히게 한다.
    print(f"실행 화면: http://{THIS_COMPUTER_ONLY}:{args.port}   (끄려면 Ctrl+C)", flush=True)
    if args.lan:
        print(f"다른 컴퓨터에서는: http://<이 컴퓨터의 주소>:{args.port}", flush=True)
    uvicorn.run(create_app(settings), host=EVERY_NETWORK if args.lan else THIS_COMPUTER_ONLY,
                port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
