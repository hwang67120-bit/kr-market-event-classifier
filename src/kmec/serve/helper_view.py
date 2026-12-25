"""도우미의 답을 말로 묻는 화면에 보낼 모양(JSON으로 바뀌는 묶음)으로 바꾼다 (docs/design.md 27번).

여기서 새로 짓는 글은 없다. 도우미가 돌려준 것을 이름을 붙여 옮길 뿐이다.
"""
from kmec.domain.explanation_lookup import WordLookup
from kmec.domain.explanations import SOURCE_CHECK_NAMES, ExplanationSet
from kmec.domain.helper_tools import TOOL_NAMES
from kmec.domain.result_row import Classification, ResultRow
from kmec.pipelines.classify_title import TitleClassified
from kmec.pipelines.explain_word import REWRITTEN_NOTE
from kmec.pipelines.helper import HelperAnswer, ToolAnswer


def classification_for_page(classification: Classification | None) -> dict | None:
    if classification is None:
        return None
    evidence = classification.evidence
    return {"category": classification.category_name, "labeler": classification.labeler,
            "terms": list(evidence.terms), "phrases": list(evidence.phrases),
            "reason": evidence.reason, "notes": list(evidence.notes)}


def row_for_page(row: ResultRow) -> dict:
    document = row.document
    return {"date": document.pub_date.isoformat(), "company": row.company, "title": document.title,
            "url": document.source_url, "source": document.source,
            "classification": classification_for_page(row.classification),
            "tags": None if row.tags is None else [str(tag) for tag in row.tags]}


def explanation_for_page(lookup: WordLookup | None, explanations: ExplanationSet) -> dict | None:
    """쉬운 설명 도구가 설명을 찾았을 때만. 찾지 못했으면 None이고, 그 까닭은 "한 일"에 적혀 있다."""
    if lookup is None or lookup.explanation is None:
        return None
    explanation = lookup.explanation
    return {"word": lookup.word, "category": lookup.category.name, "easy": explanation.easy,
            "example": explanation.example, "source_check": SOURCE_CHECK_NAMES[explanation.source_check],
            "source_note": explanation.source_note,
            "sources": [{"name": source.name, "url": source.url} for source in explanation.sources],
            "sources_read_on": explanations.sources_read_on.isoformat(), "note": REWRITTEN_NOTE}


def classified_for_page(classified: TitleClassified | None) -> dict | None:
    if classified is None:
        return None
    return {"title": classified.title, "by_rule": classification_for_page(classified.by_rule),
            "by_llm": classification_for_page(classified.by_llm), "llm_stop_reason": classified.llm_stop_reason,
            "sides_agree": classified.sides_agree}


def tool_answer_for_page(answer: ToolAnswer, explanations: ExplanationSet) -> dict:
    return {"tool": answer.call.tool, "tool_name": TOOL_NAMES[answer.call.tool], "text": answer.call.text,
            "did": list(answer.did), "rows": [row_for_page(row) for row in answer.rows],
            "explanation": explanation_for_page(answer.lookup, explanations),
            "classified": classified_for_page(answer.classified)}


def answer_for_page(answer: HelperAnswer, explanations: ExplanationSet) -> dict:
    return {"message": answer.message, "kind": answer.kind, "heard": list(answer.heard), "text": answer.text,
            "tools": [tool_answer_for_page(tool_answer, explanations) for tool_answer in answer.tools]}
