"""LLM 라벨의 분류 근거: 저장된 LLM 라벨 한 건이 왜 그 범주가 됐는지 (docs/design.md 26번).

저장된 라벨(범주와 모델의 답 원문)과 제목으로 만든다. 모델에 다시 묻지 않는다.

모델이 적은 것을 그대로 믿지 않는다. 세 가지를 거른다.

- 근거: 제목에 글자 그대로 있는 말만 근거 문구로 받는다. 제목에 없으면 빼고, 뺐다고 적는다.
- 이유: 좋은 소식인지 나쁜 소식인지 단정하는 말(JUDGMENT_WORDS)이 있으면 보이지 않는다.
- 답 원문을 읽을 수 없으면 근거와 이유를 지어내지 않고 읽을 수 없다고 적는다.

이유는 모델이 범주를 정한 뒤에 쓴 설명이다. 실제로 그 까닭으로 골랐다는 뜻은 아니다.
"""
import json

from kmec.domain.categories import PARSE_FAIL, CategorySet
from kmec.domain.evidence import MAX_REASON_CHARS, Evidence, find_in_title
from kmec.domain.label import Label
from kmec.label.llm import EVIDENCE_FIELD, LLM_LABELER_PREFIX, REASON_FIELD

# 이유에 이 낱말이 있으면 이유를 보이지 않는다. 좋고 나쁨을 단정하거나 사고팔라는 말이다.
# "매수", "매도", "상승", "하락"은 넣지 않았다. "공개매수", "영업이익 하락"처럼 제목의 사실을 옮길 때도 쓰인다.
JUDGMENT_WORDS = ("호재", "악재", "긍정적", "부정적", "추천", "유망", "수익률", "사야", "팔아야")

MAX_QUOTED_CHARS = 60   # 덧붙이는 말에 모델의 글을 옮길 때의 최대 길이
_CUT_MARK = "…"


def llm_evidence(title: str, label: Label, categories: CategorySet) -> Evidence:
    """LLM 라벨 한 건의 분류 근거."""
    if not label.labeler.startswith(LLM_LABELER_PREFIX):
        raise ValueError(f"LLM이 붙인 라벨이 아닙니다: {label.labeler!r}")
    if label.category == PARSE_FAIL:
        return Evidence("모델의 답을 읽지 못해 범주를 정하지 못했습니다.")
    chose = f"모델이 '{categories.get(label.category).name}' 범주를 골랐습니다."
    answer = _stored_answer(label.evidence)
    if answer is None:
        return Evidence(f"{chose} 저장된 답이 온전하지 않아 근거와 이유를 읽을 수 없습니다.")
    if EVIDENCE_FIELD not in answer and REASON_FIELD not in answer:
        return Evidence(f"{chose} 근거와 이유는 받지 않았습니다.")
    phrases, notes = _checked_phrase(title, answer.get(EVIDENCE_FIELD))
    return Evidence(_checked_reason(answer.get(REASON_FIELD), chose), phrases=phrases, notes=notes)


def _stored_answer(raw: str | None) -> dict | None:
    """저장된 답 원문을 읽는다. 읽을 수 없으면 None."""
    try:
        data = json.loads(raw or "")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _one_line(text: object) -> str:
    """글자의 이어진 공백과 줄 바꿈을 한 칸으로 줄인다. 글자가 아니면 빈 글자."""
    return " ".join(text.split()) if isinstance(text, str) else ""


def _cut(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars - len(_CUT_MARK)] + _CUT_MARK


def _checked_phrase(title: str, claimed: object) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """모델이 근거로 든 말을 제목에서 찾는다. (근거 문구, 덧붙이는 말)을 돌려준다."""
    claimed = _one_line(claimed)
    if not claimed:
        return (), ("모델이 근거로 든 말이 없습니다.",)
    phrase = find_in_title(title, claimed)
    if phrase is None:
        return (), (f"모델이 근거로 든 말 \"{_cut(claimed, MAX_QUOTED_CHARS)}\": 제목에 없어서 뺐습니다.",)
    return (phrase,), ()


def _checked_reason(written: object, chose: str) -> str:
    """모델이 적은 이유. 적지 않았거나 좋고 나쁨을 단정했으면 그 사실을 적은 문장으로 바꾼다."""
    reason = _one_line(written)
    if not reason:
        return f"{chose} 이유는 적지 않았습니다."
    if any(word in reason for word in JUDGMENT_WORDS):
        return f"{chose} 모델이 적은 이유에는 좋고 나쁨을 단정하는 말이 있어 보이지 않습니다."
    return _cut(reason, MAX_REASON_CHARS)
