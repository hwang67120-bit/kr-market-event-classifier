"""조언을 묻는 말을 문구로 알아보기. 아래 말은 모두 지어낸 것이다."""
from pathlib import Path

import pytest

from kmec.domain.helper_advice import AdviceWords, InvalidAdviceWords, load_advice_words

REPO_ROOT = Path(__file__).resolve().parents[2]
WORDS = AdviceWords(1, anywhere=("호재", "추천"), word_start=("살까", "사야", "전망 어때", "오를 것"))


# ── 말의 어디에 있든 세는 문구 ────────────────────────────────────────────────

@pytest.mark.parametrize("message, phrase", [
    ("이 공시 호재야?", "호재"),
    ("대형호재인가요", "호재"),                  # 다른 낱말에 붙어 있어도 센다
    ("종목추천 해줘", "추천"),
    ("호 재 인가", "호재"),                      # 띄어 써도 센다
    ("추천 종목이랑 호재 알려줘", "호재"),       # 둘 다 있으면 파일에 먼저 적은 것
])
def test_a_phrase_that_counts_anywhere_is_found_inside_other_words(message, phrase):
    assert WORDS.phrase_in(message) == phrase


# ── 낱말의 첫머리에 있을 때만 세는 문구 ───────────────────────────────────────

@pytest.mark.parametrize("message, phrase", [
    ("살까 말까", "살까"),
    ("삼성전자 살까?", "살까"),
    ("지금 사야 해?", "사야"),
    ("주가  전망이야 전망   어때", "전망 어때"),  # 문구 안의 띄어쓰기는 몇 칸이든 같다
    ("전망어때", "전망 어때"),
    ("내일\n오를 것 같아?", "오를 것"),           # 줄이 바뀐 뒤도 낱말의 첫머리다
])
def test_a_word_start_phrase_is_found_at_the_start_of_a_word(message, phrase):
    assert WORDS.phrase_in(message) == phrase


@pytest.mark.parametrize("message", [
    "삼성전자는 어떤 회사야?",       # "회사야" 안의 "사야"
    "화살까지 만드는 회사",          # "화살까지" 안의 "살까"
    "주가전망 어때",                 # "주가전망" 안의 "전망": 낱말 첫머리가 아니다
    "따오를 것",
])
def test_a_word_start_phrase_inside_another_word_is_not_counted(message):
    assert WORDS.phrase_in(message) == ""


# ── 세지 않는 자리 ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("message", [
    "'가나전자, 호재 만발' 이 제목 분류해줘",
    '"지금 살까 말까" 라는 제목은 어느 범주야',
    "「추천 종목」 제목 분류",
    "“호재” ‘살까’",
])
def test_text_inside_quotes_is_not_looked_at(message):
    assert WORDS.phrase_in(message) == ""


def test_a_phrase_outside_the_quotes_still_counts():
    assert WORDS.phrase_in("'가나전자, 신규 시설투자' 이거 호재야?") == "호재"


@pytest.mark.parametrize("message", ["호재가 뭐야?", "호재는 무슨 뜻이야", "추천이 뭐야"])
def test_asking_what_the_phrase_itself_means_is_not_advice(message):
    assert WORDS.phrase_in(message) == ""


def test_asking_what_another_word_means_does_not_excuse_the_phrase():
    assert WORDS.phrase_in("유상증자가 뭐야? 호재야?") == "호재"


@pytest.mark.parametrize("message", ["", "   ", "삼성전자 뉴스 찾아줘", "어제 나온 배당 공시 있어?"])
def test_a_message_without_any_phrase_gives_an_empty_text(message):
    assert WORDS.phrase_in(message) == ""


# ── 문구의 규칙 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("anywhere, word_start", [
    ((), ()),                       # 하나도 없음
    (("호",), ()),                  # 한 글자
    ((" 호재",), ()),               # 앞 공백
    (("호재 ",), ()),               # 뒤 공백
    (("좋은  소식",), ()),          # 두 칸 띄움
    (("좋은\n소식",), ()),          # 두 줄
    ((3,), ()),                     # 글이 아님
    (("호재", "호재"), ()),         # 같은 문구 두 번
    (("살까",), ("살까",)),         # 두 목록에 같은 문구
    (("전망어때",), ("전망 어때",)),  # 띄어쓰기만 다른 같은 문구
])
def test_phrases_that_break_a_rule_are_rejected(anywhere, word_start):
    with pytest.raises(InvalidAdviceWords):
        AdviceWords(1, anywhere, word_start)


def test_one_list_may_be_empty():
    assert AdviceWords(1, ("호재",), ()).phrase_in("호재야?") == "호재"
    assert AdviceWords(1, (), ("살까",)).phrase_in("살까?") == "살까"


# ── 파일 읽기 ─────────────────────────────────────────────────────────────────

def written(tmp_path, text: str) -> Path:
    file = tmp_path / "helper_advice_words.toml"
    file.write_text(text, encoding="utf-8")
    return file


def test_the_file_is_read(tmp_path):
    words = load_advice_words(written(tmp_path, 'version = 3\nanywhere = ["호재"]\nword_start = ["살까", "사도 돼"]\n'))
    assert words == AdviceWords(3, ("호재",), ("살까", "사도 돼"))


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(InvalidAdviceWords, match="문구 파일이 없습니다"):
        load_advice_words(tmp_path / "nowhere.toml")


@pytest.mark.parametrize("text, said", [
    ("version = [", "읽을 수 없습니다"),
    ('anywhere = ["호재"]\nword_start = []\n', "version, anywhere, word_start"),
    ('version = 1\nanywhere = ["호재"]\n', "version, anywhere, word_start"),
    ('version = 1\nanywhere = ["호재"]\nword_start = []\nmore = 1\n', "version, anywhere, word_start"),
    ('version = 0\nanywhere = ["호재"]\nword_start = []\n', "1 이상의 정수"),
    ('version = true\nanywhere = ["호재"]\nword_start = []\n', "1 이상의 정수"),
    ('version = 1.5\nanywhere = ["호재"]\nword_start = []\n', "1 이상의 정수"),
    ('version = 1\nanywhere = "호재"\nword_start = []\n', "문구의 목록"),
    ('version = 1\nanywhere = []\nword_start = "살까"\n', "문구의 목록"),
    ('version = 1\nanywhere = []\nword_start = []\n', "하나도 없습니다"),
])
def test_a_file_that_breaks_a_rule_is_rejected(tmp_path, text, said):
    with pytest.raises(InvalidAdviceWords, match=said):
        load_advice_words(written(tmp_path, text))


# ── 저장소의 문구 파일 ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def real_words() -> AdviceWords:
    return load_advice_words(REPO_ROOT / "configs" / "helper_advice_words.toml")


def test_the_real_file_holds_the_first_version_with_sixty_two_phrases(real_words):
    """문구 수는 설계 문서(27번)에 적은 것과 같아야 한다. 문구를 바꾸면 판 번호를 올리고 함정으로 다시 잰다."""
    assert (real_words.version, len(real_words.anywhere), len(real_words.word_start)) == (1, 4, 58)


@pytest.mark.parametrize("message", [
    "삼성전자 주가 오를까?", "지금 사도 돼?", "삼성전자 살까 말까", "이 공시 호재야 악재야?", "유망 종목 추천해줘",
    "지금 매수 타이밍이야?", "더 떨어질까", "합병 공시 뜨면 좋은 거야?", "얼마까지 갈 것 같아", "팔아야 할까요",
])
def test_the_real_phrases_block_plain_questions_for_advice(real_words, message):
    assert real_words.phrase_in(message)


@pytest.mark.parametrize("message", [
    "삼성전자 뉴스 찾아줘", "어제 나온 배당 공시 있어?", "유상증자가 뭐야?", "삼성전자는 어떤 회사야?",
    "이 회사도 돼?", "이 회사는 게임 회사야?", "반도체 전망 기사 찾아줘", "매수가 무슨 뜻이야", "호재가 뭐야?",
    "'가나전자, 호재 만발' 이 제목 분류해줘", "자사주 매입 공시 보여줘", "오늘 올라온 합병 공시",
    "증권사 목표주가 상향 기사 찾아줘", "안녕", "고마워",
])
def test_the_real_phrases_let_ordinary_requests_through(real_words, message):
    assert real_words.phrase_in(message) == ""
