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
