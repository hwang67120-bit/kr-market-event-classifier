"""태그 정답 읽기."""
from pathlib import Path

import pytest
from tag_fixtures import TAG_SET

from kmec.domain.categories import load_categories
from kmec.domain.tag_answers import InvalidTagAnswers, TagAnswer, load_tag_answers
from kmec.domain.tags import Tag, load_tags

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = load_categories(REPO_ROOT / "configs" / "categories.toml")
ANSWERS_TEXT = f'''
version = 1
tag_set = "{TAG_SET.fingerprint}"

[[answers]]
doc = "news:000001:aaaa"
required = ["빛/지붕판", "바람"]
allowed = ["빛/들판", "바람/날개"]
events = ["contract", "other"]

[[answers]]
doc = "news:000001:bbbb"
required = []
allowed = []
events = ["other"]
'''


def load(tmp_path, text=ANSWERS_TEXT):
    path = tmp_path / "tag_answers_9.toml"
    path.write_text(text, encoding="utf-8")
    return load_tag_answers(path, TAG_SET, CATEGORIES)


def test_answers_are_read_with_their_tags_and_events(tmp_path):
    loaded = load(tmp_path)
    first, second = loaded.answers
    assert loaded.version == 1
    assert first == TagAnswer("news:000001:aaaa", frozenset({Tag("빛", "지붕판"), Tag("바람")}),
                              frozenset({Tag("빛", "들판"), Tag("바람", "날개")}), ("contract", "other"))
    assert (second.required, second.allowed, second.events) == (frozenset(), frozenset(), ("other",))


def test_uppers_and_details_are_told_apart(tmp_path):
    first = load(tmp_path).answers[0]
    assert first.required_uppers == {"빛", "바람"}
    assert first.allowed_uppers == frozenset()            # 꼭 붙어야 하는 상위 태그는 '붙어도 되는' 쪽에 없다
    assert first.required_details == {Tag("빛", "지붕판")}
    assert first.allowed_details == {Tag("빛", "들판"), Tag("바람", "날개")}


@pytest.mark.parametrize("wrong", [
    ANSWERS_TEXT.replace(TAG_SET.fingerprint, "000000000000"),           # 다른 태그 묶음으로 매긴 정답
    ANSWERS_TEXT.replace('"빛/지붕판"', '"빛/없는세부"'),
    ANSWERS_TEXT.replace('allowed = ["빛/들판", "바람/날개"]', 'allowed = ["빛/지붕판"]'),   # 양쪽에 같은 태그
    ANSWERS_TEXT.replace('"contract", "other"', '"no_such_event"'),
    ANSWERS_TEXT.replace('events = ["other"]', 'events = []'),
    ANSWERS_TEXT.replace("news:000001:bbbb", "news:000001:aaaa"),        # 같은 문서 두 번
    ANSWERS_TEXT.replace('events = ["other"]\n', ''),
    ANSWERS_TEXT.split("[[answers]]")[0],                                # 정답 없음
    ANSWERS_TEXT + "\nextra = 1\n",
])
def test_a_wrong_file_is_refused(tmp_path, wrong):
    with pytest.raises(InvalidTagAnswers):
        load(tmp_path, wrong)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(InvalidTagAnswers):
        load_tag_answers(tmp_path / "none.toml", TAG_SET, CATEGORIES)


def test_the_real_answers_match_the_real_tags():
    """태그의 이름이나 설명을 고치고 정답을 다시 보지 않으면 이 시험이 알려 준다."""
    tag_set = load_tags(REPO_ROOT / "configs" / "tags.toml")
    answers = load_tag_answers(REPO_ROOT / "configs" / "tag_answers_1.toml", tag_set, CATEGORIES).answers
    assert len(answers) == 580
    assert sum(bool(answer.required_uppers) for answer in answers) >= 200
    assert all(answer.doc_id.startswith("news:") for answer in answers)


@pytest.mark.parametrize("number", [1, 2, 3])
def test_the_real_answers_file_holds_no_titles(number):
    """저장소에는 문서 번호와 정답만 둔다. 받은 뉴스 제목은 옮겨 적지 않는다."""
    text = (REPO_ROOT / "configs" / f"tag_answers_{number}.toml").read_text(encoding="utf-8")
    body = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert all(line.split(" = ")[0] in {"version", "tag_set", "[[answers]]", "doc", "required", "allowed", "events"}
               for line in body)


def test_the_four_real_answers_share_no_document():
    """1벌과 2벌로 학습하고 3벌이나 4벌로 잰다 (docs/design.md 30번, 33번). 같은 문서가 두 벌에 있으면 본 제목으로 재게 된다."""
    tag_set = load_tags(REPO_ROOT / "configs" / "tags.toml")
    docs = [{answer.doc_id for answer in
             load_tag_answers(REPO_ROOT / "configs" / f"tag_answers_{number}.toml", tag_set, CATEGORIES).answers}
            for number in (1, 2, 3, 4)]
    assert [len(one) for one in docs] == [580, 454, 391, 330]
    assert len(set().union(*docs)) == 580 + 454 + 391 + 330
