# kr-market-event-classifier

한국 상장사의 공시와 뉴스 제목을 매일 모아 "무슨 사건인지"를 분류하고 화면으로 보여 주는 서비스입니다.

**상태: 1주 차 조각 5(규칙 라벨)의 코드까지 만들었습니다. 실제 호출은 아직 하지 않았고(인증키 발급 전), 받은 자료도 측정한 숫자도 없습니다.**

## 하는 것과 하지 않는 것

- 합니다: 수집, 정제, 라벨, 작은 분류 모델 학습, 평가, 매일 도는 서비스.
- 하지 않습니다: 주가 예측, 투자 조언.

## 계획

전체 계획은 [docs/plan.md](docs/plan.md)에 있습니다. 왜 만드는지, 완성 기준, 성공 기준, 시험 방법이 들어 있습니다. 성공 기준의 숫자는 측정 전에 이 문서에 확정해 둡니다.

어떻게 만드는지는 [docs/design.md](docs/design.md)에 있습니다. 자료 형식, 저장, 계층별 파일, 1주 차 작업 순서가 들어 있습니다.

결정한 것과 버린 것은 [docs/decisions.md](docs/decisions.md)에 날짜와 함께 적습니다.

## 구조

| 폴더 | 내용 |
|---|---|
| `src/kmec/domain` | 범주 이름, 자료 형식, 날짜 경계 |
| `src/kmec/store` | 저장과 읽기 |
| `src/kmec/collect` | 바깥에서 받기 (공시, 뉴스, 주가) |
| `src/kmec/label` | 규칙 라벨, LLM 라벨 |
| `src/kmec/train` | 학습 |
| `src/kmec/evaluate` | 평가, 오류 분석 |
| `src/kmec/serve` | API, 화면 |
| `src/kmec/pipelines` | 위 계층을 순서대로 묶는 실행 진입점 |
| `tests/` | 시험 |
| `configs/` | 설정값 |
| `docs/` | 계획, 결정 기록, 보고서 |
| `results/` | 집계 숫자 (받은 원본은 올리지 않습니다) |

계층은 한쪽으로만 부릅니다: `domain` ← `store` ← `collect`·`label`·`train`·`evaluate` ← `pipelines`·`serve`. 이 규칙은 `tests/test_layers.py`가 검사합니다.

## 시험 실행

```bash
python -m pytest
```

인터넷과 GPU 없이 돕니다.

## 실행

저장소 폴더에서 실행합니다. 패키지를 설치하지 않고 쓰므로 `PYTHONPATH=src`를 앞에 붙입니다.

```bash
# 공시 목록 받기 (인증키는 .env 에)
PYTHONPATH=src .venv/bin/python -m kmec.pipelines.collect dart --from 2026-01-02 --to 2026-01-02

# 받아 둔 원본을 문서로 바꾸고 건수 검사 (인터넷을 쓰지 않음)
PYTHONPATH=src .venv/bin/python -m kmec.pipelines.normalize dart
# 고른 종목의 문서 수도 함께 보기
PYTHONPATH=src .venv/bin/python -m kmec.pipelines.normalize dart --stocks 000001,000002

# 공시 문서에 규칙 라벨을 붙이고 범주별 건수 보기 (인터넷을 쓰지 않음)
PYTHONPATH=src .venv/bin/python -m kmec.pipelines.label_rules
```

## 자료 출처

| 자료 | 출처 | 조건 |
|---|---|---|
| 공시 목록 | 금융감독원 Open DART | 인증키는 환경 변수로만 씁니다. 받은 원본은 저장소에 올리지 않습니다. |
| 하루 단위 주가 | 공공데이터포털 금융위원회_주식시세정보 | 공공누리 제4유형(출처 표시, 상업적 이용 금지, 변경 금지). 원자료를 다시 배포하지 않습니다. |
| 뉴스 제목 | 네이버 뉴스 검색 API | 이용 조건을 확인하는 중입니다. 확인 전에는 수집하지 않습니다. |

## 작업 방식

- 조각(한 번에 올리는 작은 단위)마다 시험을 모두 통과해야 올립니다.
- 정한 것, 바꾼 것, 버린 것은 날짜와 함께 `docs/decisions.md`에 남깁니다.
- 확인하지 못한 것은 확인하지 못했다고 적습니다.

## 라이선스

아직 정하지 않았습니다.
