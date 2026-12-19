@echo off
rem 실행 화면을 띄운다 (윈도우). 저장소 어디에서 불러도 되고, 탐색기에서 두 번 눌러도 된다.
rem
rem   scripts\ui.bat              이 컴퓨터에서만 열림: http://127.0.0.1:8000 .
rem   scripts\ui.bat --lan        집 안의 다른 컴퓨터에서도 열림.
rem   scripts\ui.bat --port 8080
rem
rem 끄려면 Ctrl+C.
rem 리눅스에서는 scripts/ui.sh 를 쓴다.
setlocal
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m kmec.serve %*
