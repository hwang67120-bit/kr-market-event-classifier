"""도우미의 답을 말로 묻는 화면에 보낼 묶음으로 바꾸는 곳."""
import json
from datetime import date, time
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.explanation_lookup import look_up_word
from kmec.domain.explanations import SOURCE_CHECK_NAMES, load_explanations
from kmec.domain.helper_tools import ANSWERABLE, CLASSIFY_TITLE, EXPLAIN_WORD, FIND_NEWS, ToolCall
from kmec.domain.result_row import COMPANY_NOT_NAMED, Classification, ResultRow
from kmec.domain.tags import Tag
from kmec.pipelines.classify_title import TitleClassified
from kmec.pipelines.explain_word import REWRITTEN_NOTE
from kmec.pipelines.helper import HelperAnswer, ToolAnswer
from kmec.serve.helper_view import (
    answer_for_page,
    classification_for_page,
    classified_for_page,
    explanation_for_page,
    row_for_page,
    tool_answer_for_page,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = load_categories(REPO_ROOT / "configs" / "categories.toml")
EXPLANATIONS = load_explanations(REPO_ROOT / "configs" / "explanations.toml", CATEGORIES)


def look_up(word: str):
    return look_up_word(word, EXPLANATIONS, CATEGORIES)


BY_RULE = Classification("rule:v1", "financing", "증자·감자·사채", Evidence("제목에 낱말이 있다", terms=("유상증자",)))
BY_LLM = Classification("llm:fake:p2", "financing", "증자·감자·사채",
                        Evidence("새 주식을 낸다는 제목", phrases=("유상증자결정",), notes=("덧붙이는 말",)))
NEWS = Document("news:1", "news", "000001", "가나다전자", "가나다, 새 공장 착공", date(2026, 1, 8), time(9, 0),
                source_url="https://news.example.invalid/1")


def test_a_classification_keeps_its_category_name_and_its_evidence():
    assert classification_for_page(BY_LLM) == {
        "category": "증자·감자·사채", "labeler": "llm:fake:p2", "terms": [], "phrases": ["유상증자결정"],
        "reason": "새 주식을 낸다는 제목", "notes": ["덧붙이는 말"]}
    assert classification_for_page(None) is None


def test_a_row_shows_the_date_company_title_address_and_classification():
    row = ResultRow(NEWS, BY_RULE, (Tag("반도체", "HBM"), Tag("조선")), True)

    assert row_for_page(row) == {
        "date": "2026-01-08", "company": "가나다전자", "title": "가나다, 새 공장 착공",
        "url": "https://news.example.invalid/1", "source": "news",
        "classification": classification_for_page(BY_RULE), "tags": ["반도체/HBM", "조선"]}


def test_a_row_without_classification_tags_or_a_named_company_says_so_with_empty_values():
    shown = row_for_page(ResultRow(NEWS, None, None, False))

    assert (shown["company"], shown["classification"], shown["tags"]) == (COMPANY_NOT_NAMED, None, None)
    assert row_for_page(ResultRow(NEWS, None, (), True))["tags"] == []      # 붙여 봤지만 없는 것과 구분한다


def test_an_explanation_is_shown_with_its_sources_and_the_day_they_were_read():
    shown = explanation_for_page(look_up("유상증자"), EXPLANATIONS)

    explanation = EXPLANATIONS.of("financing")
    assert shown["word"] == "유상증자" and shown["category"] == "증자·감자·사채"
    assert (shown["easy"], shown["example"]) == (explanation.easy, explanation.example)
    assert shown["sources"] == [{"name": source.name, "url": source.url} for source in explanation.sources]
    assert shown["sources_read_on"] == EXPLANATIONS.sources_read_on.isoformat()
    assert shown["note"] == REWRITTEN_NOTE
    assert shown["source_check"] == SOURCE_CHECK_NAMES[explanation.source_check] != explanation.source_check   # 사람 말로


def test_no_explanation_is_shown_for_a_word_that_was_not_found():
    assert explanation_for_page(look_up("양자컴퓨터"), EXPLANATIONS) is None
    assert explanation_for_page(None, EXPLANATIONS) is None


def test_a_classified_title_shows_both_sides():
    shown = classified_for_page(TitleClassified("주요사항보고서(유상증자결정)", BY_RULE, BY_LLM, None))

    assert shown == {"title": "주요사항보고서(유상증자결정)", "by_rule": classification_for_page(BY_RULE),
                     "by_llm": classification_for_page(BY_LLM), "llm_stop_reason": None, "sides_agree": True}


def test_a_title_the_model_was_not_asked_about_shows_why():
    shown = classified_for_page(TitleClassified("제목", BY_RULE, None, "Ollama에 닿지 못했습니다"))

    assert (shown["by_llm"], shown["llm_stop_reason"], shown["sides_agree"]) == (None, "Ollama에 닿지 못했습니다", None)
    assert classified_for_page(None) is None


def test_a_tool_answer_carries_what_was_done_and_only_what_it_found():
    answer = ToolAnswer(ToolCall(FIND_NEWS, "가나다"), ("한 일 하나", "한 일 둘"), rows=(ResultRow(NEWS, None, None, True),))

    shown = tool_answer_for_page(answer, EXPLANATIONS)

    assert shown == {"tool": "find_news", "tool_name": "뉴스 찾기", "text": "가나다", "did": ["한 일 하나", "한 일 둘"],
                     "rows": [row_for_page(ResultRow(NEWS, None, None, True))], "explanation": None, "classified": None}


def test_a_whole_answer_can_be_sent_as_json():
    answer = HelperAnswer("유상증자가 뭐야?", ANSWERABLE, ("고른 도구: 쉬운 설명(유상증자), 제목 분류",), "", (
        ToolAnswer(ToolCall(EXPLAIN_WORD, "유상증자"), ("찾음",), lookup=look_up("유상증자")),
        ToolAnswer(ToolCall(CLASSIFY_TITLE), ("분류함",), classified=TitleClassified("제목", BY_RULE, BY_LLM, None)),
    ))

    shown = answer_for_page(answer, EXPLANATIONS)

    assert json.loads(json.dumps(shown, ensure_ascii=False)) == shown
    assert (shown["message"], shown["kind"], shown["heard"], shown["text"]) == (
        "유상증자가 뭐야?", "answerable", ["고른 도구: 쉬운 설명(유상증자), 제목 분류"], "")
    assert [tool["tool"] for tool in shown["tools"]] == ["explain_word", "classify_title"]
    assert shown["tools"][0]["explanation"]["word"] == "유상증자" and shown["tools"][1]["classified"]["sides_agree"]
