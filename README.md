# kr-market-event-classifier

한국 상장사의 공시와 뉴스 제목을 매일 모아 "무슨 사건인지"를 분류하고 화면으로 보여 주는 서비스입니다.

**상태: MVP(가장 작은 완성품)까지 만들었습니다. 견본 공시(지어낸 공시)로 수집 → 정제 → 규칙 라벨 한 바퀴가 명령으로 돕니다. 말로 묻는 화면에서는 말을 적으면 공시·뉴스 도우미가 뉴스와 공시를 물을 때 새로 받아 찾아 주고, 제목을 분류하고, 낱말을 쉬운 말로 설명합니다. LLM 라벨(제목을 로컬 LLM에 물어 범주를 붙이는 것)은 명령으로 붙입니다. 실제 공시(하루치 1,352건)와 실제 뉴스 제목(10종목 이틀 치 2,244건)도 받아 보았습니다. 뉴스 정제(회사와 관련 없는 제목을 걸러 내는 것)와, 그 정제를 재는 함정 검사도 만들었습니다. 테마 가르기(테마를 넣으면 그 테마의 기사만 보여 주는 것)는 방식을 정했고, 그 방식을 재는 테마 함정 검사와, 제목을 직접 넣어 보는 명령(칸 묻기)까지 만들었습니다. 뉴스에 범주를 붙이는 일과 테마 칸을 붙이는 일은 아직 하지 않습니다. 모델을 측정한 숫자는 아직 없습니다.**

지수 보기(2026-12-27): 지수(코스피, 코스닥)의 하루 값을 받아 지난 날들과 견준 숫자를 보여 주는 명령을 만들었습니다. 가짜 자료로 하는 시험은 통과하지만 **진짜 지수 자료로는 아직 확인하지 못했습니다**(공공데이터포털에서 이 자료의 활용신청을 해야 합니다).

태그 미세 조정(2026-12-27): 작은 모델(Qwen2.5-1.5B-Instruct)을 태그 정답 1벌로 미세 조정(이미 만들어진 모델을 내 자료로 조금 더 학습시키는 것)해 보았습니다. 학습에 쓰지 않은 태그 정답 2벌로 한 번 재니 상위 태그 정밀도 0.95, 재현율 0.73이었고, **재기 전에 정한 선(재현율 0.90 이상)을 넘지 못했습니다.** 그래서 쓰지 않습니다. 태그는 그전의 방식(정밀도 0.95, 재현율 0.91)으로 붙입니다. 미세 조정하지 않은 같은 모델은 0.60 / 0.26이었습니다. 자세한 것은 [docs/design.md](docs/design.md) 29번에 있습니다.

한 번 더 쟀습니다(같은 날): 두 정답의 기준을 맞추고 학습 제목을 1,034개로 늘린 뒤, 다른 주의 뉴스로 새로 만든 태그 정답 3벌(391개)로 한 번 쟀습니다. 재기 전에 선과 건수를 먼저 커밋했습니다. 정밀도 0.96, 재현율 0.85로 **이번에도 선을 넘지 못했습니다**(선 언저리). 같은 3벌에서 그전의 방식은 0.88 / 0.93, 미세 조정하지 않은 같은 모델은 0.67 / 0.31이었습니다. 미리 정한 대로 쓰지 않고, 미세 조정은 여기서 끝냈습니다(30번).

작은 분류 모델(2026-12-29): 처음 계획에 있던 "작은 분류 모델 학습"을 했습니다. 제목을 넣으면 상위 태그마다 점수를 내는 모델 두 가지를 태그 정답 1벌과 2벌(1,034개)로 학습해, 태그 정답 3벌(391개)로 한 번씩 쟀습니다. 재기 전에 선과 고르는 법을 먼저 커밋했습니다. 글자 조각 방식은 정밀도 0.92, 재현율 0.83, 문장 벡터 방식은 0.94 / 0.80으로 **둘 다 선(재현율 0.90 이상)을 넘지 못했습니다.** 그래서 쓰지 않습니다. 선을 넘은 것은 그전의 방식(낱말 규칙과 LLM 물음을 합친 것, 0.88 / 0.93) 하나입니다. 글자 조각 방식은 LLM 없이 제목 하나에 0.0001초가 걸립니다(그전의 방식은 0.64초). 태그 정답 3벌은 앞에서 한 번 쓴 자료라 처음 쓰는 자료로 잰 것보다 약한 숫자입니다(31번).

자동 라벨로 학습(2026-12-29): 사람이 정답을 더 매기는 대신, 선을 넘은 그전의 방식이 뉴스 5,044건에 붙여 둔 태그(자동 라벨)로 분류 모델을 다시 학습했습니다. 학습 제목은 1,034개에서 3,488개로 늘었습니다. 재는 데는 새로 만든 태그 정답 4벌(330개, 꼭 붙어야 하는 상위 태그 159개)을 썼고, 재기 전에 선과 고르는 법을 먼저 커밋했습니다. **새 모델 넷 모두 선을 넘지 못해 쓰지 않습니다.** 가장 가까운 것이 139개를 맞혔고 선은 144개입니다. 학습 정답만 쓴 것(130개)보다 3 ~ 9개 늘었지만, 나아졌다고 말하기에는 약한 차이입니다. 같은 4벌에서 그전의 방식은 정밀도 0.94, 재현율 0.92로 선을 넘었습니다(33번).

설계를 합쳐 견주기(2026-12-30): 곧바로 다시 재지 않고 재는 설계부터 고쳤습니다. 이미 한 번씩 쓴 태그 정답 3벌과 4벌(721개)은 "고르는 자료"로 돌려, 여기서 나온 숫자는 성과로 적지 않습니다. 분류 모델 둘과 낱말 규칙, 그전의 방식을 합치는 설계 다섯 가지를 견줬고, 새 재는 정답을 써 볼 만한지 가르는 문(선보다 조금 높은 값, 한 벌에서 고른 값이 다른 벌에서도 선을 넘을 것)을 세어 보기 전에 커밋했습니다. 문을 넘은 것은 "두 모델의 점수 평균" 하나입니다(정밀도 0.89, 재현율 0.92, LLM에 묻지 않음). 턱걸이로 넘었고, **새 재는 정답으로는 아직 재지 않았습니다.** 그래서 지금도 쓰지 않습니다(34번).

새 주의 뉴스로 한 번 재기(2026-12-30): 고른 설계(두 모델의 점수 평균)를, 어떤 방식도 본 적 없는 제목 758개(태그 정답 5벌, 꼭 붙어야 하는 상위 태그 330개)로 한 번만 쟀습니다. 판정을 가르는 값은 재기 전에 커밋해 두었습니다. 결과는 정밀도 0.92, 재현율 0.897로 **선 언저리**입니다(선은 0.80, 0.90). 선을 넘었다고도 못 넘었다고도 적지 않습니다. LLM에 묻는 방식(0.93, 0.906)과는 가를 수 없었고, 방산 태그의 재현율이 0.56으로 낮았습니다. 약점: 같은 일을 다룬 제목이 많은 이틀치 뉴스이고, 정답은 한 사람이 매겼습니다(`docs/design.md` 35번).

## 바로 해 보기 (인증키 없이)

저장소 폴더에서 화면을 띄우고, 브라우저에서 `http://127.0.0.1:8000`을 엽니다. 아래 명령은 윈도우의 터미널(PowerShell)에 칩니다. 탐색기에서 `scripts\ui.bat`을 두 번 눌러도 됩니다.

```powershell
scripts\ui.bat
```

화면은 한 장입니다. 말로 묻는 화면입니다(2026-12-26에 그전의 단추 화면을 지웠습니다).

- 아래 칸에 말을 적으면 공시·뉴스 도우미가 도구(뉴스 찾기, 공시 찾기, 제목 분류, 쉬운 설명) 가운데 쓸 것을 골라 쓰고, 무엇을 했는지와 결과를 보여 줍니다. 예: "삼성전자 뉴스 찾아줘", "삼성전자 공시 보여줘", "유상증자가 뭐야?". Ollama가 켜져 있어야 합니다. Ollama는 모델을 GPU에 올려 두고 물음에 답하는 프로그램이고, 이 PC 안에서 돕니다.
- 입력 칸 아래의 "찾는 곳"에서 고릅니다.
  - 새로 받기: 물을 때마다 뉴스는 네이버에서, 공시는 DART에서 새로 받아 찾습니다. 받은 것은 저장하지 않습니다. 인증 정보가 `.env`에 있어야 하고, 공시는 DART의 회사 고유번호 파일도 한 번 받아 두어야 합니다(아래 "실행"의 `corp_codes`). 준비가 안 된 쪽은 까닭을 답에 적고 저장된 자료에서 찾습니다.
  - 저장된 실제 자료: 명령으로 받아 둔 공시와 뉴스에서 찾습니다.
  - 견본 자료: 견본 공시(지어낸 공시)에서 찾습니다. 인증키가 없어도 됩니다. 먼저 아래 "실행"의 첫 명령(`filings_cycle --demo`)으로 견본 자료를 만들어 둡니다.
- 주가 예측, 사고파는 판단, 좋은 소식·나쁜 소식 판정은 하지 않습니다. 그런 말은 정해 둔 문구("오를까", "사도 돼", "호재" 등 62개)가 있으면 모델에 묻지 않고 바로 막고, 문구가 없으면 모델이 알아보게 합니다. 어느 쪽이든 도구를 쓰지 않고 하지 않는다고 답합니다.
- 도구를 고르는 것은 로컬 LLM입니다. 답을 아는 지어낸 말 60개(함정 2벌)로 재 보니 도구는 60개 모두 맞게 골랐고 넘길 글은 48곳 가운데 47곳이 맞아, 재기 전에 정한 선을 지켰습니다(설계 27번. 한 번 잰 것이고 지어낸 말입니다). 그래도 틀릴 수 있으므로 답의 맨 위에 "알아들은 것"(고른 도구, 버린 글)을 늘 보여 줍니다.
- 화면은 자료를 바꾸지 않습니다. 수집, 정제, 라벨, 시험은 명령으로 합니다(아래 "시험 실행"과 "실행").
- 기본으로는 띄운 컴퓨터에서만 열립니다. 집 안의 다른 컴퓨터에서 보려면 `scripts\ui.bat --lan`으로 띄웁니다.

처음 한 번은 실행 환경(이 저장소만 쓰는 파이썬 폴더 `.venv`)을 만들고 패키지를 설치합니다. 파이썬 3.12 이상이 있어야 합니다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e . --group dev
```

- 이 문서의 명령은 윈도우 기준입니다. 2026-12-20부터 실행과 시험을 윈도우 PC에서 합니다.
- 리눅스에서는 `.venv\Scripts\python.exe` 자리에 `.venv/bin/python`을, `scripts\ui.bat` 자리에 `bash scripts/ui.sh`를 씁니다. 2026-12-19까지 리눅스에서 돌렸습니다. 위의 설치 명령은 윈도우에서만 확인했습니다.

## 하는 것과 하지 않는 것

- 합니다: 수집, 정제, 라벨, 작은 분류 모델 학습, 평가, 매일 도는 서비스.
- 하지 않습니다: 주가 예측, 투자 조언.

## 계획

전체 계획은 [docs/plan.md](docs/plan.md)에 있습니다. 왜 만드는지, 완성 기준, 성공 기준, 시험 방법이 들어 있습니다. 성공 기준의 숫자는 측정 전에 이 문서에 확정해 둡니다.

어떻게 만드는지는 [docs/design.md](docs/design.md)에 있습니다. 자료 형식, 저장, 계층별 파일, 1주 차 작업 순서가 들어 있습니다. 테마 가르기(테마를 넣으면 그 테마의 기사만 보여 주는 것)의 설계와 잰 숫자도 들어 있습니다(18번). 뉴스 제목에 테마 칸을 붙여 저장하는 것(테마 라벨, 18번)과 그것을 다른 모델로 한 번 더 확인하는 것(테마 확인, 22번)까지 만들었습니다. 2026-12-22에는 테마 여섯 칸 대신 태그(상위 태그 12개와 세부 태그, 한 제목에 여러 개)를 붙이고, 대화가 조건을 버리지 않고 찾게 고쳤습니다(23번).

MVP(가장 작은 완성품)의 범위와 결과는 [docs/mvp.md](docs/mvp.md)에 있습니다.

말로 묻는 화면은 2026-12-26에 만들었습니다(2026-12-25에 방향을 고침). 말을 적으면 공시·뉴스 도우미가 찾기, 분류, 설명 가운데 할 일을 골라 하고, 한 일과 근거를 답에 보여 줍니다. 도우미가 쓰는 도구 넷(공시 찾기, 뉴스 찾기, 제목 분류, 쉬운 설명)은 명령으로도 돌려 볼 수 있습니다(아래 "실행"). 아직 없는 것: 앞의 말 이어받기, 검증 상태, 주가를 견주는 도구(중급). 설계와 잰 숫자는 [docs/design.md](docs/design.md) 27번에 있습니다.

결정한 것과 버린 것은 [docs/decisions.md](docs/decisions.md)에 날짜와 함께 적습니다.

만들다가 만난 문제와 그 까닭을 찾은 과정은 [docs/troubleshooting.md](docs/troubleshooting.md)에 있습니다.

LLM에 묻는 명령은 시작할 때 모델을 내렸다가 늘 같은 물음을 먼저 보냅니다. 같은 제목에 같은 답이 나오게 하려는 것이고, 실행마다 3~4초가 더 듭니다(트러블슈팅 기록 1번).

## 구조

| 폴더 | 내용 |
|---|---|
| `src/kmec/domain` | 범주 이름, 자료 형식, 날짜 경계 |
| `src/kmec/store` | 저장과 읽기 |
| `src/kmec/collect` | 바깥에서 받기 (공시, 뉴스, 주가) |
| `src/kmec/label` | 규칙 라벨, LLM 라벨, 테마 가르기의 물음, 태그 붙이기의 물음 |
| `src/kmec/train` | 학습 |
| `src/kmec/evaluate` | 평가, 오류 분석 |
| `src/kmec/serve` | 실행 화면 |
| `src/kmec/pipelines` | 위 계층을 순서대로 묶는 실행 진입점 |
| `tests/` | 시험 |
| `configs/` | 설정값, 견본 공시, 함정 자료, 태그 묶음과 태그 정답 |
| `scripts/` | 한 줄짜리 실행 파일 |
| `docs/` | 계획, 결정 기록, 보고서 |
| `results/` | 집계 숫자, 함정 검사의 제목별 결과 (받은 원본은 올리지 않습니다) |

계층은 한쪽으로만 부릅니다: `domain` ← `store` ← `collect`·`label`·`train`·`evaluate` ← `pipelines` ← `serve`. 이 규칙은 `tests/test_layers.py`가 검사합니다.

## 시험 실행

```powershell
.venv\Scripts\python.exe -m pytest
```

거의 모든 시험은 인터넷과 GPU 없이 돕니다. LLM이 필요한 곳은 가짜 Ollama로 시험합니다.

`tests/real_llm` 폴더의 시험 11개만 진짜 Ollama에 묻습니다. 라벨러, 명령, 테마 칸 묻기, 제목 분류 도구, 도구 고르기, 말로 묻는 화면이 진짜 모델과도 도는지 봅니다. Ollama가 꺼져 있거나 모델이 없으면 이 11개는 건너뜁니다(실패가 아닙니다). 켜져 있으면 1분쯤 더 걸립니다. 자료는 임시 폴더에만 쌓이고 실제 자료와 견본 자료는 열지 않습니다.

```powershell
# 진짜 LLM에 묻는 시험만 돌리기
.venv\Scripts\python.exe -m pytest tests\real_llm

# 진짜 LLM에 묻는 시험을 빼고 돌리기 (LLM으로 무엇을 재는 동안에는 이렇게 돌립니다)
.venv\Scripts\python.exe -m pytest -m "not real_llm"
```

## 실행

저장소 폴더에서 실행합니다. 위 "바로 해 보기"의 설치를 마친 뒤여야 합니다.

```powershell
# 견본 공시로 한 바퀴: 수집 → 정제 → 규칙 라벨 (인증키와 인터넷이 필요 없음)
.venv\Scripts\python.exe -m kmec.pipelines.filings_cycle --demo
# 실제 공시로 한 바퀴 (인증키는 .env 에)
.venv\Scripts\python.exe -m kmec.pipelines.filings_cycle --from 2026-01-02 --to 2026-01-02

# 아래는 단계를 하나씩 돌리는 명령
# 공시 목록 받기 (인증키는 .env 에)
.venv\Scripts\python.exe -m kmec.pipelines.collect dart --from 2026-01-02 --to 2026-01-02

# 뉴스 제목 받기: configs/stocks.toml 의 종목마다 네이버 뉴스 검색 (인증 정보는 .env 에. 아래 설명 참고)
.venv\Scripts\python.exe -m kmec.pipelines.collect news --from 2026-01-02 --to 2026-01-02

# 받아 둔 원본을 문서로 바꾸고 건수 검사 (인터넷을 쓰지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.normalize dart
# 고른 종목의 문서 수도 함께 보기
.venv\Scripts\python.exe -m kmec.pipelines.normalize dart --stocks 000001,000002
# 뉴스 원본을 문서로: 제목에 회사 이름이 없어도 문서가 된다. 이름이 있는지는 "종목 연관성"(직접 관련, 종목 미확인)으로 따로 센다
# 그전 규칙(이름이 없으면 뺀다)으로 빼 두었던 뉴스가 있으면 이때 문서로 옮긴다
.venv\Scripts\python.exe -m kmec.pipelines.normalize news

# 함정 검사: 답을 아는 지어낸 제목(configs/news_traps.toml)으로 뉴스 정제를 잰다 (인터넷을 쓰지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.news_traps

# 테마 함정 검사: 답을 아는 지어낸 제목(configs/theme_traps_2.toml)으로 테마 가르기를 잰다 (Ollama가 켜져 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.theme_traps --traps 2
# 견줄 방식 넷도 함께 재고, 제목별 결과를 results/ 에 적기 (임베딩 모델 bge-m3 도 Ollama에 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.theme_traps --traps 2 --compare --save

# 칸 묻기: 제목을 직접 넣어 LLM이 어느 테마 칸에 넣는지 본다 (Ollama가 켜져 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.theme_ask "누리산업, 옥상 발전 설비 수주"
# 제목을 적지 않으면 한 줄에 하나씩 받는다 (빈 줄에서 끝남)
.venv\Scripts\python.exe -m kmec.pipelines.theme_ask

# 테마 라벨: 저장된 뉴스 제목마다 어느 테마 칸인지 LLM에 물어 저장해 둔다 (Ollama가 켜져 있어야 함. 870건에 4분쯤)
# 이미 붙인 제목은 다시 묻지 않는다. 뉴스를 더 받았으면 다시 돌린다
# 끝까지 붙이면 테마 확인을 이어서 돌린다: 테마 칸으로 간 뉴스를 확인하는 모델에 한 번 더 묻는다
.venv\Scripts\python.exe -m kmec.pipelines.label_theme
# 테마 확인에서 걸러진 뉴스 보기 (LLM에 묻지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.confirm_theme --rejected

# 옛 대화(테마 여섯 칸만 알아들음. 아래의 새 대화가 뒤를 이음)
# 말하듯 적은 것을 알아듣고, 테마별로 나눠 둔 뉴스 전부에서 찾아 답한다 (Ollama가 켜져 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.theme_chat "햇빛으로 전기 만드는 회사 소식 있어?"
# 종목 이름을 적으면 그 종목의 뉴스를 찾는다. 테마와 함께 적어도 된다
.venv\Scripts\python.exe -m kmec.pipelines.theme_chat "삼성전자 뉴스 알려줘"

# 태그 붙이기: 저장된 뉴스 제목마다 태그(상위 태그/세부 태그)를 붙여 저장해 둔다. 한 제목에 여러 개가 붙을 수 있다
# (Ollama가 켜져 있어야 함. 같은 제목은 한 번만 묻고, 붙인 것은 다시 묻지 않는다. 설정의 방식이 E이면 Ollama가 없어도 됨)
.venv\Scripts\python.exe -m kmec.pipelines.tag_news
# 뉴스 제목에 사건의 종류(범주)도 붙여 둔다. 새 대화가 "수주", "배당" 같은 조건을 살필 때 읽는다
.venv\Scripts\python.exe -m kmec.pipelines.label_llm --source news

# 새 대화: 말에서 조건(종목, 날짜, 태그, 사건의 종류)을 알아듣고, 조건에 모두 맞는 뉴스만 찾아 답한다
# 알아듣지 못한 말은 답에 밝히고, 없으면 0건이라고 답한다. 낱말로 알아듣지 못한 말이 있을 때만 LLM에 묻는다
.venv\Scripts\python.exe -m kmec.pipelines.news_chat "삼성전자 반도체 수주 뉴스만"
.venv\Scripts\python.exe -m kmec.pipelines.news_chat "어제 태양광 뉴스"

# 태그를 붙이는 방식들(A~F)을 같은 태그 정답으로 견주어 잰다 (Ollama와, 정답의 뉴스가 든 DB가 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.compare_tag_methods --events
# 태그 정답 2벌로, 낱말로만 붙이는 방식 E만 잰다 (Ollama가 없어도 됨). B와 D를 합친 방식은 F
.venv\Scripts\python.exe -m kmec.pipelines.compare_tag_methods --answers 2 --methods E

# 실제 제목 함정 검사: 정답 칸을 매겨 둔 실제 뉴스 제목으로 칸 고르기를 잰다 (Ollama와, 뉴스 제목을 받아 둔 DB가 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.real_title_traps --traps 1
# 매겨 둔 정답을 제목과 함께 보기 (LLM에 묻지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.real_title_traps --traps 1 --answers

# 공시 문서에 규칙 라벨을 붙이고 범주별 건수 보기 (인터넷을 쓰지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.label_rules

# 공시 찾기: 저장된 공시에서 조건(회사, 날짜, 범주)에 모두 맞는 것을 분류 근거, 원문 주소와 함께 보기 (자료는 읽기만 함)
.venv\Scripts\python.exe -m kmec.pipelines.find_filings --demo --company 가나전자
.venv\Scripts\python.exe -m kmec.pipelines.find_filings --demo --category 배당·자사주 --from 2026-12-08 --to 2026-12-11

# 뉴스 찾기: 저장된 뉴스 제목에서 조건(종목, 날짜, 태그, 사건의 종류)에 모두 맞는 것을 보기 (자료는 읽기만 함. 뉴스를 받아 둔 DB가 있어야 함)
.venv\Scripts\python.exe -m kmec.pipelines.find_news --stock 삼성전자 --limit 5
.venv\Scripts\python.exe -m kmec.pipelines.find_news --tag 반도체/HBM --event 수주·공급계약

# 제목 분류: 적어 넣은 제목에 규칙과 LLM이 각각 범주와 근거를 붙여 보여 줌 (저장하지 않음. --rule-only 면 Ollama 없이 돎)
.venv\Scripts\python.exe -m kmec.pipelines.classify_title "주요사항보고서(유상증자결정)"
.venv\Scripts\python.exe -m kmec.pipelines.classify_title --rule-only "단일판매ㆍ공급계약체결"

# 쉬운 설명: 범주나 낱말을 쉬운 설명 사전에서 찾아 출처와 함께 보여 줌 (사전에 없으면 없다고 답함. LLM에 묻지 않음)
.venv\Scripts\python.exe -m kmec.pipelines.explain_word 유상증자
.venv\Scripts\python.exe -m kmec.pipelines.explain_word 배당·자사주 주식 양자컴퓨터

# 공시·뉴스 도우미: 말을 적으면 도구를 골라 쓰고, 한 일과 결과를 보여 줌 (Ollama가 켜져 있어야 함. 말로 묻는 화면과 같은 일)
.venv\Scripts\python.exe -m kmec.pipelines.helper "유상증자가 뭐야?" "어제 나온 배당 공시 있어?"
# 새로 받아 찾기: 뉴스는 네이버에서, 공시는 DART에서 물을 때 새로 받는다 (받은 것은 저장하지 않음. 인증 정보는 .env 에)
.venv\Scripts\python.exe -m kmec.pipelines.helper --fresh "삼성전자 뉴스 찾아줘"
.venv\Scripts\python.exe -m kmec.pipelines.helper --fresh "삼성전자 공시 보여줘"
# 견본 자료에서 찾기
.venv\Scripts\python.exe -m kmec.pipelines.helper --demo --today 2026-12-10 "가나전자 공시 보여줘"

# 회사 고유번호 파일 받기: 공시를 새로 받아 찾으려면 한 번 받아 둔다 (DART에 요청 한 번. data/ 에 두고 저장소에는 올리지 않음)
# 파일이 이미 있으면 받지 않는다. 회사가 새로 상장되거나 이름이 바뀌었으면 --again 으로 다시 받는다
.venv\Scripts\python.exe -m kmec.pipelines.corp_codes

# 지수 보기: 지수(코스피, 코스닥)의 하루 값을 물을 때 받아, 전 거래일·한 주 전·한 달 전·1년 전과 견준 숫자와 최근 1년의 최저·최고를 보여 줌
# 받은 값은 저장하지 않는다. 실시간이 아니다 (그날 값은 다음 영업일 오후 1시 뒤에 나옴). 앞으로 오를지 내릴지는 말하지 않는다
# 인증키는 .env 에. 공공데이터포털에서 "금융위원회_지수시세정보" 활용신청이 되어 있어야 한다
.venv\Scripts\python.exe -m kmec.pipelines.market_index
.venv\Scripts\python.exe -m kmec.pipelines.market_index 코스피

# 도구 고르기 함정: 답을 아는 지어낸 말 60개로 도구 고르기를 잰다 (Ollama가 켜져 있어야 함. 5분쯤)
# 적지 않으면 가장 새 벌(2벌, configs/helper_traps_2.toml)을 잰다. 1벌은 --set 1
.venv\Scripts\python.exe -m kmec.pipelines.helper_traps
.venv\Scripts\python.exe -m kmec.pipelines.helper_traps --set 1
# 모델에 묻지 않고, 낱말로만 고르는 기준선만 재기
.venv\Scripts\python.exe -m kmec.pipelines.helper_traps --words-only

# 견본 공시 20건에 LLM 라벨 붙이기 (Ollama가 켜져 있어야 함. 아래 설명 참고)
.venv\Scripts\python.exe -m kmec.pipelines.label_llm --source dart --demo --limit 20

# 같은 일을 프롬프트 2판으로 (범주와 함께 근거와 이유도 받음. 1판의 라벨은 그대로 남음)
.venv\Scripts\python.exe -m kmec.pipelines.label_llm --source dart --demo --limit 20 --prompt 2
```

LLM 라벨은 Ollama를 부릅니다. Ollama의 주소와 모델은 `configs/base.toml`의 `[llm]`에 있습니다. LLM이 다른 컴퓨터에 있으면 `configs/local.toml`을 만들어 그 컴퓨터의 주소를 적습니다(이 파일은 저장소에 올라가지 않습니다). 모델은 `qwen3:8b`를 씁니다. Ollama가 있는 컴퓨터에서 `ollama pull qwen3:8b`로 받습니다(5.2GB). 테마 확인만은 다른 모델 `qwen2.5:latest`에 묻습니다(`[theme]`의 `confirm_model`). `ollama pull qwen2.5:latest`로 받습니다(4.7GB). 모델을 나눈 까닭은 [설계](docs/design.md) 22번에 있습니다.

```toml
[llm]
base_url = "http://<LLM이 있는 컴퓨터의 주소>:11434"
```

중간에 끊겨도 붙인 라벨은 남고, 같은 명령을 다시 실행하면 남은 것부터 이어서 합니다.

뉴스 수집은 네이버의 무료 한도 안에서만 돕니다. 실행 한 번과 하루에 보낼 수 있는 요청 수를 `configs/base.toml`의 `[naver]`에 정해 두었고, 그 수에 닿으면 요청을 보내지 않고 멈춥니다. 네이버는 한 검색어에 최신 1,000건까지만 주므로, 지난 기사는 받을 수 없고 매일 모아야 쌓입니다.

함정 검사는 남아야 하는 제목(진짜)과 걸러져야 하는 제목(가짜)을 실제 정제 코드에 넣어 보고, 종류별로 몇 개를 맞게 가렸는지 보여 줍니다. 함정은 임시 폴더에서만 돌고 실제 자료에는 들어가지 않습니다. 지금은 66개 중 60개를 맞히고, 하나라도 틀리면 실패로 끝나게 해 두어서 실패로 끝납니다. 틀리는 6개는 정제가 놓치는 것을 알고 넣어 둔 것입니다(종목 목록에 적어 두지 않은 줄인 이름, 이름은 있지만 회사의 일이 아닌 제목). 함정과 정제 규칙을 같은 사람이 만들었으므로, 이 점수만으로 정제가 좋다고 말할 수는 없습니다.

테마 함정 검사는 찾는 테마(지금은 태양광)의 제목만 남기는지를 잽니다. 제목 하나를 로컬 LLM에 주고 테마 칸(태양광, 풍력, 수력 등과 "관계없음") 가운데 하나를 고르게 한 뒤, 답을 아는 제목 47개 가운데 몇 개를 맞게 가렸는지 보여 줍니다. 함정은 두 벌이고 `--traps 1`, `--traps 2`로 고릅니다. 2026-12-18에 잰 값은 첫째 함정 47개, 둘째 함정 46개입니다. 틀린 제목 하나는 물을 때마다 답이 바뀌어서, 다시 재면 1쯤 달라질 수 있습니다. 이 검사는 실제 자료를 읽지도 쓰지도 않습니다. 함정과 프롬프트를 같은 사람이 썼고 실제 기사로는 재지 않았습니다. 숫자와 한계는 [docs/design.md](docs/design.md) 18번에, 제목별 결과는 `results/2026-12-18-theme-traps/`에 있습니다.

칸 묻기는 제목을 직접 넣어 보는 명령입니다. 제목마다 LLM이 고른 칸과, 찾는 테마(기본은 태양광)로 남는지 걸러지는지를 한 줄로 보여 줍니다. `--target 풍력`처럼 찾는 테마를 바꿀 수 있고, `--compare`를 붙이면 LLM 예/아니오의 답도 함께 나옵니다. 물은 제목과 답은 어디에도 적어 두지 않습니다. 실행 화면의 "테마 칸 묻기"로도 같은 것을 할 수 있습니다.

## 미세 조정

작은 모델을 태그 정답으로 미세 조정하고 재는 명령입니다. 두 번 쟀고 두 번 다 선을 넘지 못해 쓰지 않습니다([docs/design.md](docs/design.md) 29번, 30번). 지금의 명령은 둘째 재기(1벌과 2벌로 학습, 3벌로 재기)를 합니다. 정답 세 벌의 제목이 모두 든 DB가 있어야 돕니다(실제 자료에는 없습니다. 30번). 다시 해 보려면 아래가 있어야 합니다.

- NVIDIA 그래픽카드. RTX 4060 8GB에서 학습할 때 메모리를 3.1GB 썼습니다.
- 학습용 실행 환경 `.venv-train`. 학습 라이브러리(4.5GB쯤)는 여기에만 깝니다. 시험과 다른 명령이 쓰는 실행 환경(`.venv`)과 따로입니다.
- 바탕이 되는 모델(2.9GB, 라이선스 apache-2.0). Hugging Face에서 받아 `artifacts/`에 둡니다.
- 태그 정답의 제목이 모두 든 DB. 하나라도 없으면 명령이 "할 수 없음"으로 멈춥니다. 태그 정답은 제목에 회사 이름이 없는 뉴스까지 정제한 자료에서 뽑았습니다.

```powershell
# 학습용 실행 환경 만들기 (한 번만)
py -3.14 -m venv .venv-train
.venv-train\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv-train\Scripts\python.exe -m pip install transformers peft bitsandbytes accelerate
.venv-train\Scripts\python.exe -m pip install --no-deps -e .

# 바탕이 되는 모델 받기 (한 번만)
.venv-train\Scripts\python.exe -m kmec.pipelines.tune_tags fetch
# 태그 정답 1벌과 2벌로 학습한다. 에폭(학습 자료를 한 번 다 보는 것)마다 떼어 둔 제목으로 재고 결과를 남긴다
.venv-train\Scripts\python.exe -m kmec.pipelines.tune_tags train
# 태그 정답 3벌로 잰다: 고른 에폭의 것으로, 그리고 미세 조정하지 않은 모델로
.venv-train\Scripts\python.exe -m kmec.pipelines.tune_tags measure --epoch 5
.venv-train\Scripts\python.exe -m kmec.pipelines.tune_tags measure --untuned
```

쓴 판은 파이썬 3.14, torch 2.14.1+cu126, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0입니다. 위의 설치 명령은 판을 정해 두지 않았습니다. 학습하는 동안에는 Ollama가 모델을 올려 두지 않게 합니다(그래픽카드 메모리를 나눠 쓰게 됩니다).

## 작은 분류 모델

제목을 넣으면 상위 태그마다 점수를 내는 작은 모델을 태그 정답으로 학습하고 재는 명령입니다. LLM에 묻지 않습니다. 설계와 결과는 [docs/design.md](docs/design.md) 31번과 33번에 있습니다. 여섯 모델 모두 선을 넘지 못해 쓰지 않습니다.

- `ngram`: 제목을 글자 조각(이어진 글자 한두 세 개)의 무게로 바꿔 선형 모델을 학습합니다. 그래픽카드가 없어도 됩니다.
- `vector`: 받아 둔 작은 LLM이 낸 문장 벡터(글을 숫자 줄로 바꾼 것) 위에 선형 모델을 학습합니다. 그래픽카드와 받아 둔 모델이 있어야 합니다("미세 조정"의 `fetch`).

**PC의 PowerShell에서, 저장소 폴더에서** 실행합니다. 학습용 실행 환경(`.venv-train`)의 파이썬을 씁니다. 정답의 제목이 모두 든 DB가 있어야 하고, 없으면 "할 수 없음"으로 멈춥니다.

```powershell
# 태그 정답 1벌과 2벌 안에서 후보와 기준값을 고르고, 고른 것으로 학습해 artifacts/tag_classifier/ 에 남긴다
.venv-train\Scripts\python.exe -m kmec.pipelines.train_tag_classifier train --features ngram
# 학습해 둔 모델로 태그 정답 3벌을 잰다
.venv-train\Scripts\python.exe -m kmec.pipelines.train_tag_classifier measure --features ngram
# 자동 라벨(그전의 방식이 DB에 붙여 둔 태그)도 써서 학습한다. --labels 는 answers(기본값), auto, both 가운데 하나
.venv-train\Scripts\python.exe -m kmec.pipelines.train_tag_classifier train --features ngram --labels both
# 그 모델로 태그 정답 4벌을 잰다. --answers 는 3(기본값)이나 4
.venv-train\Scripts\python.exe -m kmec.pipelines.train_tag_classifier measure --features ngram --labels both --answers 4
```

- `--labels auto`와 `both`는 DB에 자동 라벨이 붙어 있어야 합니다. 없으면 "할 수 없음"으로 멈춥니다.
- 모델은 `artifacts/tag_classifier/` 아래에 이름별로 남습니다(`ngram`, `ngram-auto`, `ngram-both`, `vector`, ...).

분류 모델 하나로는 선을 넘지 못해, 이미 있는 것들을 합치는 설계(두 모델의 점수 평균, 낱말 규칙을 더하기, 애매한 제목만 그전의 방식에 맡기기)를 견주는 명령을 더했습니다. 고르는 자료(태그 정답 3벌과 4벌)에서 세고, LLM에는 묻지 않습니다. 여기서 나온 숫자는 고르는 데만 쓰고 성과로 적지 않습니다(34번).

```powershell
# 학습해 둔 모델 둘(ngram-both, vector-both)과 재어 둔 결과 파일을 읽어 설계들을 견준다
.venv-train\Scripts\python.exe -m kmec.pipelines.choose_tag_design
# 고른 설계를 처음 보는 제목(태그 정답 5벌)으로 한 번 잰다. 잰 결과가 있으면 다시 재지 않는다
.venv-train\Scripts\python.exe -m kmec.pipelines.measure_tag_design
```

학습하는 코드의 시험은 torch가 있어야 돌아, 평소의 시험 실행에서는 건너뜁니다. 학습용 실행 환경에는 pytest가 없으므로 평소의 실행 환경에 깔린 것을 빌려 씁니다.

```powershell
$env:PYTHONPATH = ".venv\Lib\site-packages"; .venv-train\Scripts\python.exe -m pytest -q tests\train; $env:PYTHONPATH = $null
```

## 자료 출처

| 자료 | 출처 | 조건 |
|---|---|---|
| 공시 목록 | 금융감독원 Open DART | 인증키는 환경 변수로만 씁니다. 받은 원본은 저장소에 올리지 않습니다. |
| 하루 단위 주가 | 공공데이터포털 금융위원회_주식시세정보 | 자료 페이지의 이용허락범위는 "공공저작물 : 출처표시 (제 1유형)"입니다(2026-12-27에 읽음). 원자료를 다시 배포하지 않습니다. 받는 코드는 아직 없습니다. |
| 지수의 하루 값 | 공공데이터포털 금융위원회_지수시세정보 | 자료 페이지의 이용허락범위는 "공공저작물 : 출처표시 (제 1유형)"입니다(2026-12-27에 읽음). 물을 때 받고 저장하지 않습니다. 실시간이 아닙니다(그날 값은 다음 영업일 오후 1시 뒤). 진짜 자료로는 아직 확인하지 못했습니다(활용신청 전). |
| 뉴스 제목 | 네이버 뉴스 검색 (NAVER API HUB) | 무료 한도 안에서만 씁니다. 제목과 주소만 저장하고 기사 요약은 저장하지 않습니다. 받은 원본은 저장소에 올리지 않습니다. 저장·표시에 관한 약관은 아직 확인하지 못했습니다. |

## 작업 방식

- 조각(한 번에 올리는 작은 단위)마다 시험을 모두 통과해야 올립니다.
- 정한 것, 바꾼 것, 버린 것은 날짜와 함께 `docs/decisions.md`에 남깁니다.
- 확인하지 못한 것은 확인하지 못했다고 적습니다.

## 라이선스

아직 정하지 않았습니다.
