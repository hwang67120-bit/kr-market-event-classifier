import pytest

from kmec.domain.stocks import InvalidStocks, Stock, load_stocks

TWO_STOCKS = """
[[stocks]]
code = "000001"
name = "시험전자"

[[stocks]]
code = "00000A"
name = "SIHEOM홀딩스"
query = "시험홀딩스"
"""


def write(tmp_path, text):
    path = tmp_path / "stocks.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_stocks_are_read_in_the_order_written(tmp_path):
    assert load_stocks(write(tmp_path, TWO_STOCKS)) == (
        Stock(code="000001", name="시험전자", query="시험전자"),          # 검색어를 적지 않으면 회사 이름
        Stock(code="00000A", name="SIHEOM홀딩스", query="시험홀딩스"),
    )


def test_spaces_around_values_are_dropped(tmp_path):
    text = '[[stocks]]\ncode = " 000001 "\nname = " 시험전자 "\nquery = " 시험 전자 "\n'
    assert load_stocks(write(tmp_path, text)) == (Stock("000001", "시험전자", "시험 전자"),)


@pytest.mark.parametrize("text", [
    "",                                                              # 아무것도 없음
    "stocks = []\n",                                                 # 종목이 없음
    'stocks = "000001"\n',                                           # 목록이 아님
    TWO_STOCKS + "\n[other]\nx = 1\n",                               # 모르는 표
    '[[stocks]]\nname = "시험전자"\n',                                # 코드 없음
    '[[stocks]]\ncode = "000001"\n',                                 # 이름 없음
    '[[stocks]]\ncode = "00001"\nname = "시험전자"\n',                # 5자리
    '[[stocks]]\ncode = "00000a"\nname = "시험전자"\n',               # 소문자
    '[[stocks]]\ncode = 1\nname = "시험전자"\n',                      # 글자가 아님
    '[[stocks]]\ncode = "000001"\nname = "  "\n',                    # 빈 이름
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nquery = ""\n',   # 빈 검색어
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nmarket = "Y"\n', # 모르는 항목
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = "시험전자서비스"\n',      # 목록이 아님
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = [1]\n',                  # 글자가 아님
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = ["  "]\n',               # 빈 이름
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = ["다른회사"]\n',          # 회사 이름이 들어 있지 않음
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = ["시험전자"]\n',          # 회사 이름 그대로
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nquery = "시험"\nlookalikes = ["시험"]\n',  # 검색어 그대로
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nlookalikes = ["시험전자판매", "시험전자판매"]\n',  # 겹침
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = "시전"\n',                 # 목록이 아님
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = 7\n',                      # 목록이 아님
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = [7]\n',                    # 글자가 아님
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = [" "]\n',                  # 빈 이름
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시"]\n',                 # 한 글자
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시험전자"]\n',            # 회사 이름 그대로
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시험전자그룹"]\n',        # 회사 이름이 들어 있어 이미 찾는다
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nquery = "시험"\naliases = ["시험 전자"]\n',  # 검색어가 들어 있음
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\nquery = "SH전자"\naliases = ["시험전자그룹"]\n',  # 검색어는 없지만 회사 이름이 들어 있음
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시전", "시전"]\n',        # 겹침
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시전", "SH 시전"]\n',     # 다른 줄인 이름이 들어 있음
    '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시전"]\nlookalikes = ["시전"]\n',  # 줄인 이름 그대로
    TWO_STOCKS + '\n[[stocks]]\ncode = "000001"\nname = "다른회사"\n',               # 코드가 겹침
    TWO_STOCKS + '\n[[stocks]]\ncode = "000003"\nname = "시험전자"\n',               # 검색어가 겹침
    TWO_STOCKS + '\n[[stocks]]\ncode = "000003"\nname = "셋째"\nquery = "시험홀딩스"\n',  # 검색어가 겹침
    "".join(f'[[stocks]]\ncode = "{n:06d}"\nname = "회사{n}"\n' for n in range(51)),  # 51개
])
def test_a_wrong_stock_list_is_refused(tmp_path, text):
    with pytest.raises(InvalidStocks):
        load_stocks(write(tmp_path, text))


def test_fifty_stocks_are_accepted(tmp_path):
    text = "".join(f'[[stocks]]\ncode = "{n:06d}"\nname = "회사{n}"\n' for n in range(50))
    assert len(load_stocks(write(tmp_path, text))) == 50


# ── 비슷한 다른 이름 ──────────────────────────────────────────────────────────

def test_lookalikes_are_read(tmp_path):
    text = ('[[stocks]]\ncode = "000001"\nname = "시험자동차"\nquery = "시험차"\n'
            'lookalikes = [" 시험차증권 ", "시험자동차부품"]\n')
    assert load_stocks(write(tmp_path, text)) == (
        Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권", "시험자동차부품")),)
    assert load_stocks(write(tmp_path, TWO_STOCKS))[0].lookalikes == ()     # 적지 않으면 없음


# ── 줄인 이름 ─────────────────────────────────────────────────────────────────

def test_aliases_are_read(tmp_path):
    text = ('[[stocks]]\ncode = "000001"\nname = "SH시험전자"\n'
            'aliases = [" 시험전자 ", "시전"]\nlookalikes = ["시전서비스"]\n')
    assert load_stocks(write(tmp_path, text)) == (
        Stock("000001", "SH시험전자", "SH시험전자", aliases=("시험전자", "시전"), lookalikes=("시전서비스",)),)
    assert load_stocks(write(tmp_path, TWO_STOCKS))[0].aliases == ()        # 적지 않으면 없음


def test_a_two_letter_alias_is_accepted(tmp_path):
    text = '[[stocks]]\ncode = "000001"\nname = "시험전자"\naliases = ["시전"]\n'
    assert load_stocks(write(tmp_path, text))[0].aliases == ("시전",)


MAKER = Stock("000002", "SH시험전자", "SH시험전자", aliases=("시험전자", "시전"), lookalikes=("시전서비스",))


@pytest.mark.parametrize("title, named", [
    ("SH시험전자, 주주총회 소집", True),
    ("시험전자, 공급계약 체결", True),                  # 줄인 이름
    ("시전이 공장을 열었다", True),                     # 줄인 이름 뒤에 조사
    ("SH 시험전자, 분기 배당", True),                   # 띄어 썼지만 줄인 이름이 들어 있다
    ("시험 전자 부품 수요 증가", False),                # 적어 두지 않은 모양은 이름이 아니다
    ("시전서비스, 운영 시간 변경", False),              # 줄인 이름이 든 다른 이름뿐
    ("시전·시전서비스, 같은 날 주주총회", True),
    ("코스피 상승 마감", False),
])
def test_a_stock_is_named_by_its_aliases_too(title, named):
    assert MAKER.is_named_in(title) is named


CAR = Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권", "시험차증권우"))


@pytest.mark.parametrize("title, named", [
    ("시험차, 신차 출시", True),
    ("시험자동차, 주주총회 소집", True),                # 검색어가 아니라 정식 이름으로 쓴 제목
    ("오늘 시험차가 공장을 열었다", True),              # 이름 뒤에 조사
    ("코스피 상승 마감", False),
    ("시험 차량 판매 증가", False),                     # 띄어 쓴 것은 이름이 아니다
    ("시험차증권, 대표이사 선임", False),               # 비슷한 다른 이름뿐
    ("시험차증권우 상장", False),                       # 더 긴 비슷한 이름도 통째로 뺀다
    ("시험차·시험차증권, 같은 날 주주총회", True),       # 둘 다 있으면 이 회사 기사다
    ("시험차증권, 시험자동차 지분 매입", True),
    ("시험시험차증권차 판매", False),                   # 비슷한 이름을 뺀 자리의 양옆이 붙어 이름이 되면 안 된다
    ("", False),
])
def test_a_stock_is_named_only_outside_its_lookalikes(title, named):
    assert CAR.is_named_in(title) is named


def test_the_lookalike_found_in_a_title_is_reported():
    assert CAR.lookalike_in("시험차증권, 대표이사 선임") == "시험차증권"
    assert CAR.lookalike_in("시험차, 신차 출시") is None
    assert Stock("000002", "시험전자", "시험전자").lookalike_in("시험전자서비스") is None


def test_names_skip_repeats_and_blanks():
    assert Stock("000001", "시험전자", "시험전자").names == ("시험전자",)
    assert Stock("000001", "시험자동차", "시험차").names == ("시험자동차", "시험차")
    assert Stock("000001", "시험전자", "").names == ("시험전자",)
    assert Stock("000001", "시험자동차", "시험차", aliases=("시차", "시험차")).names == ("시험자동차", "시험차", "시차")
    assert Stock("000001", "시험전자", "").is_named_in("아무 제목") is False     # 빈 이름은 어디에도 없다
