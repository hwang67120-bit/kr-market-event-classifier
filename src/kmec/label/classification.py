"""라벨 한 건을 "분류"(kmec.domain.result_row.Classification)로 바꾼다 (docs/design.md 27번).

분류는 사람에게 보여 줄 모양이다: 누가 붙였는지, 범주 키와 범주 이름, 분류 근거.
규칙이 붙인 라벨이면 규칙의 분류 근거를, LLM이 붙인 라벨이면 LLM의 분류 근거를 만든다.
찾기 도구(find_filings, find_news)와 제목 분류 도구(classify_title)가 함께 쓴다.
"""
from kmec.domain.categories import PARSE_FAIL, PARSE_FAIL_NAME, CategorySet
from kmec.domain.label import Label
from kmec.domain.result_row import Classification
from kmec.label.llm import LLM_LABELER_PREFIX
from kmec.label.llm_evidence import llm_evidence
from kmec.label.rule_evidence import rule_evidence
from kmec.label.rules import RULE_LABELER_PREFIX


def classification_of(title: str, label: Label, categories: CategorySet) -> Classification:
    """제목에 붙은 라벨 한 건의 분류. 규칙이나 LLM이 붙인 라벨이 아니면 ValueError."""
    if label.labeler.startswith(RULE_LABELER_PREFIX):
        evidence = rule_evidence(title, label, categories)
    elif label.labeler.startswith(LLM_LABELER_PREFIX):
        evidence = llm_evidence(title, label, categories)
    else:
        raise ValueError(f"규칙이나 LLM이 붙인 라벨이 아닙니다: {label.labeler!r}")
    # 모델의 답을 읽지 못한 라벨은 범주 목록에 없는 자리를 쓴다. 그 자리의 이름을 따로 적는다.
    name = PARSE_FAIL_NAME if label.category == PARSE_FAIL else categories.get(label.category).name
    return Classification(label.labeler, label.category, name, evidence)
