"""분류 근거: 형식이 맞는지, 근거 문구를 제목에 있는 글자 그대로 뽑는지."""
import pytest

from kmec.domain.evidence import MAX_REASON_CHARS, Evidence, InvalidEvidence, find_in_title


def test_evidence_keeps_its_three_parts():
    evidence = Evidence("낱말 때문에 분류했습니다.", terms=("유상증자",), phrases=("유상 증자",))
    assert (evidence.reason, evidence.terms, evidence.phrases) == (
        "낱말 때문에 분류했습니다.", ("유상증자",), ("유상 증자",))


def test_evidence_may_have_a_reason_only():
    evidence = Evidence("낱말이 없어서 분류했습니다.")
    assert (evidence.terms, evidence.phrases) == ((), ())


def test_the_reason_is_one_line_that_is_not_too_long():
    Evidence("가" * MAX_REASON_CHARS)
    for reason in ("", "   ", "첫 줄\n둘째 줄", "가" * (MAX_REASON_CHARS + 1), None, 3):
        with pytest.raises(InvalidEvidence, match="이유"):
            Evidence(reason)


@pytest.mark.parametrize("values", [("",), ("  ",), ("첫 줄\n둘째 줄",), (None,), (3,), ["유상증자"], "유상증자"])
def test_terms_and_phrases_are_tuples_of_one_line_texts(values):
    with pytest.raises(InvalidEvidence, match="근거 낱말"):
        Evidence("이유입니다.", terms=values)
    with pytest.raises(InvalidEvidence, match="근거 문구"):
        Evidence("이유입니다.", phrases=values)
    with pytest.raises(InvalidEvidence, match="덧붙이는 말"):
        Evidence("이유입니다.", notes=values)


def test_evidence_can_carry_notes_about_what_was_left_out():
    evidence = Evidence("이유입니다.", notes=("모델이 근거로 든 말이 없습니다.",))
    assert evidence.notes == ("모델이 근거로 든 말이 없습니다.",)
    assert Evidence("이유입니다.").notes == ()


# ── 제목에서 찾기 ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("title, wanted, found", [
    ("주요사항보고서(유상증자결정)", "유상증자", "유상증자"),
    ("주요사항보고서 (유상 증자 결정)", "유상증자", "유상 증자"),          # 제목이 띄어 쓴 경우
    ("주요사항보고서(유상증자결정)", "유상 증자", "유상증자"),             # 찾는 말이 띄어 쓴 경우
    ("유  상\t증 자 결정", "유상증자", "유  상\t증 자"),
    ("유상증자결정", "유상증자결정", "유상증자결정"),                       # 제목 전체
    ("소송등의제기ㆍ신청", "제기ㆍ신청", "제기ㆍ신청"),                     # 제목의 끝
    ("소 송 제기 뒤 다시 소송", "소송", "소 송"),                            # 여러 번 나오면 처음 것
    ("[기재정정]주요사항보고서(소송등의제기)", "소송", "소송"),
    ("Samsung Biologics 공급계약", "samsung", None),                        # 대소문자는 같게 보지 않는다
    ("주요사항보고서(유상증자결정)", "무상증자", None),
    ("주요사항보고서", "", None),
    ("주요사항보고서", "   ", None),
    ("", "소송", None),
    ("   ", "소송", None),
    ("소송", "소송등의제기", None),                                         # 찾는 말이 제목보다 길다
])
def test_the_phrase_is_taken_from_the_title_as_it_is_written(title, wanted, found):
    assert find_in_title(title, wanted) == found


@pytest.mark.parametrize("title", ["주요사항보고서 (유상 증자 결정)", " 유 상 증 자 ", "가나다 유상증자"])
def test_the_found_phrase_is_always_a_part_of_the_title_without_spaces_around(title):
    phrase = find_in_title(title, "유상증자")
    assert phrase in title
    assert phrase == phrase.strip()
    assert "".join(phrase.split()) == "유상증자"
