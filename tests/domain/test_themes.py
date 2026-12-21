import pytest

from kmec.domain.themes import (
    CONFIRMED,
    REJECTED,
    UNREAD_BUCKET,
    UNREAD_VERDICT,
    UNRELATED_BUCKET,
    VERDICT_NAMES,
    VERDICTS,
    InvalidThemes,
    ThemeBucket,
    ThemeConfirmation,
    ThemeGroup,
    ThemeLabel,
)

# 아래 칸은 모두 시험용으로 지어낸 것이다.
SUN = ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일")
WIND = ThemeBucket("바람", "바람으로 전기를 만드는 일")
WATER = ThemeBucket("물", "물로 전기를 만드는 일")
GROUP = ThemeGroup((SUN, WIND, WATER))


def test_a_group_keeps_its_buckets_in_the_written_order():
    assert GROUP.names == ("햇빛", "바람", "물")


def test_a_title_can_also_go_to_the_unrelated_bucket():
    assert GROUP.choices == ("햇빛", "바람", "물", UNRELATED_BUCKET)


def test_a_bucket_is_found_by_its_name():
    assert GROUP.bucket("바람") is WIND


def test_siblings_are_the_other_buckets_of_the_group():
    assert GROUP.siblings_of("바람") == (SUN, WATER)


@pytest.mark.parametrize("ask", [GROUP.bucket, GROUP.siblings_of])
def test_a_name_outside_the_group_is_an_error(ask):
    with pytest.raises(InvalidThemes, match="묶음에 없는 칸"):
        ask("불")


@pytest.mark.parametrize("name, description", [
    ("", "설명"), ("햇빛", ""), (" 햇빛", "설명"), ("햇빛", "설명 "), ("햇\n빛", "설명"),
    ("햇빛", "첫 줄\n둘째 줄"),      # 프롬프트에 한 줄로 들어가야 한다
    (3, "설명"), ("햇빛", None),
])
def test_a_bucket_needs_a_one_line_name_and_description(name, description):
    with pytest.raises(InvalidThemes):
        ThemeBucket(name, description)


@pytest.mark.parametrize("name", [UNRELATED_BUCKET, UNREAD_BUCKET])
def test_a_name_with_its_own_meaning_cannot_be_declared_as_a_theme(name):
    with pytest.raises(InvalidThemes, match="칸 이름으로 쓸 수 없습니다"):
        ThemeBucket(name, "아무것도 아닌 것")


def test_a_group_needs_at_least_two_buckets():
    with pytest.raises(InvalidThemes, match="2개 이상"):
        ThemeGroup((SUN,))


def test_a_group_cannot_hold_two_buckets_of_one_name():
    with pytest.raises(InvalidThemes, match="이름이 같은 칸"):
        ThemeGroup((SUN, WIND, ThemeBucket("햇빛", "다른 설명")))


# ── 묶음의 지문 ───────────────────────────────────────────────────────────────

def test_the_same_buckets_give_the_same_short_fingerprint():
    again = ThemeGroup((ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일"), WIND, WATER))
    assert GROUP.fingerprint == again.fingerprint
    assert len(GROUP.fingerprint) == 12 and set(GROUP.fingerprint) <= set("0123456789abcdef")


@pytest.mark.parametrize("changed", [
    ThemeGroup((ThemeBucket("해", SUN.description), WIND, WATER)),          # 칸의 이름이 바뀜
    ThemeGroup((ThemeBucket(SUN.name, "햇빛으로 물을 데우는 일"), WIND, WATER)),   # 칸의 설명이 바뀜
    ThemeGroup((WIND, SUN, WATER)),                                        # 칸의 순서가 바뀜
    ThemeGroup((SUN, WIND)),                                               # 칸이 빠짐
])
def test_any_change_to_the_buckets_changes_the_fingerprint(changed):
    assert changed.fingerprint != GROUP.fingerprint


# ── 테마 라벨 ─────────────────────────────────────────────────────────────────

def test_a_theme_label_says_which_bucket_a_document_went_to():
    label = ThemeLabel("news:000001:abc", GROUP.fingerprint, "llm:fake-model-1b:p1", "햇빛")
    assert (label.doc_id, label.bucket) == ("news:000001:abc", "햇빛")


@pytest.mark.parametrize("field", ["doc_id", "theme_group", "labeler", "bucket"])
@pytest.mark.parametrize("empty", ["", "  ", None])
def test_a_theme_label_needs_every_field(field, empty):
    values = {"doc_id": "news:000001:abc", "theme_group": "aaaaaaaaaaaa",
              "labeler": "llm:fake-model-1b:p1", "bucket": "햇빛", field: empty}
    with pytest.raises(InvalidThemes, match="비어 있습니다"):
        ThemeLabel(**values)


# ── 테마 확인 ─────────────────────────────────────────────────────────────────

CONFIRMATION = {"doc_id": "news:000001:abc", "theme_group": "aaaaaaaaaaaa", "labeler": "llm:fake-model-1b:p1",
                "confirmer": "llm:fake-confirmer-1b:p1", "verdict": CONFIRMED}


def test_a_theme_confirmation_says_what_the_confirming_model_found():
    confirmation = ThemeConfirmation(**CONFIRMATION)
    assert (confirmation.confirmer, confirmation.verdict) == ("llm:fake-confirmer-1b:p1", CONFIRMED)


@pytest.mark.parametrize("verdict", VERDICTS)
def test_the_three_verdicts_are_accepted_and_each_has_a_name(verdict):
    assert ThemeConfirmation(**{**CONFIRMATION, "verdict": verdict}).verdict == verdict
    assert VERDICT_NAMES[verdict]


def test_the_verdicts_are_confirmed_rejected_and_unread():
    assert VERDICTS == (CONFIRMED, REJECTED, UNREAD_VERDICT)
    assert [VERDICT_NAMES[verdict] for verdict in VERDICTS] == ["확인됨", "걸러짐", "답을 읽지 못함"]


@pytest.mark.parametrize("verdict", ["예", "yes", "", None])
def test_any_other_verdict_is_rejected(verdict):
    with pytest.raises(InvalidThemes, match="가운데 하나여야 합니다"):
        ThemeConfirmation(**{**CONFIRMATION, "verdict": verdict})


@pytest.mark.parametrize("field", ["doc_id", "theme_group", "labeler", "confirmer"])
@pytest.mark.parametrize("empty", ["", "  ", None])
def test_a_theme_confirmation_needs_every_field(field, empty):
    with pytest.raises(InvalidThemes, match="비어 있습니다"):
        ThemeConfirmation(**{**CONFIRMATION, field: empty})
