"""규칙 라벨의 분류 근거: 저장된 규칙 라벨 한 건이 왜 그 범주가 됐는지 (docs/design.md 26번).

저장된 라벨(범주와 걸린 낱말)과 제목만으로 만든다. 규칙 파일은 다시 읽지 않는다.
규칙을 고친 뒤에도, 예전 규칙으로 붙인 라벨을 붙일 때의 까닭 그대로 설명하려는 것이다.

네 가지 경우가 있다.

1. 걸린 낱말이 제목에 있다. 가장 흔하다.
2. 걸린 낱말이 없고 범주가 "어디에도 들지 않음"(fallback)이다. 규칙에 적어 둔 낱말이 제목에 없었다는 뜻이다.
   그 공시가 정말 "기타"인지는 알 수 없다. 규칙이 모르는 것이다.
3. 걸린 낱말이 기록되어 있는데 지금 제목에는 없다. 제목이 바뀌었을 때만 생긴다.
4. 걸린 낱말이 기록되어 있지 않은데 범주는 fallback 이 아니다. 왜 그 범주인지 알 수 없다.
"""
from kmec.domain.categories import CategorySet
from kmec.domain.evidence import Evidence, find_in_title
from kmec.domain.label import Label
from kmec.label.rules import RULE_LABELER_PREFIX


def rule_evidence(title: str, label: Label, categories: CategorySet) -> Evidence:
    """규칙 라벨 한 건의 분류 근거."""
    if not label.labeler.startswith(RULE_LABELER_PREFIX):
        raise ValueError(f"규칙이 붙인 라벨이 아닙니다: {label.labeler!r}")
    category_name = categories.get(label.category).name
    keyword = label.evidence
    if not keyword:
        return _evidence_without_keyword(category_name, is_fallback=label.category == categories.fallback)
    phrase = find_in_title(title, keyword)
    if phrase is None:
        return Evidence(
            f"라벨을 붙일 때는 낱말 \"{keyword}\" 때문에 '{category_name}' 범주로 분류했는데, "
            "지금 제목에는 그 낱말이 없습니다.",
            terms=(keyword,))
    return Evidence(f"제목에 있는 낱말 \"{keyword}\" 때문에 '{category_name}' 범주로 분류했습니다.",
                    terms=(keyword,), phrases=(phrase,))


def _evidence_without_keyword(category_name: str, *, is_fallback: bool) -> Evidence:
    if is_fallback:
        return Evidence(f"규칙에 적어 둔 낱말이 제목에 하나도 없어서 '{category_name}' 범주로 분류했습니다.")
    return Evidence(f"걸린 낱말이 기록되어 있지 않아, 왜 '{category_name}' 범주가 됐는지 알 수 없습니다.")
