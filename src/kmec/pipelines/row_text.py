"""표의 한 줄(kmec.domain.result_row)을 명령 화면에 적을 글로 바꾼다 (docs/design.md 27번).

명령이 아니다. 도구의 명령들(find_filings, find_news, classify_title)이 함께 쓴다.
적는 글은 모두 표의 한 줄에 든 것이다. 여기서 새로 지어내는 글은 "아직 붙지 않음" 같은 빈 자리 표시뿐이다.
"""
from kmec.domain.document import Document
from kmec.domain.result_row import Classification, ResultRow
from kmec.domain.tags import Tag

NEWS_SOURCE = "news"   # 태그는 뉴스에만 붙는다. 공시의 줄에는 태그 줄을 적지 않는다


def _tags_line(tags: tuple[Tag, ...] | None) -> str:
    if tags is None:
        return "  태그: 아직 붙지 않음"
    return f"  태그: {', '.join(str(tag) for tag in tags)}" if tags else "  태그: 없음 (붙여 봤지만 맞는 태그가 없었음)"


def classification_lines(classification: Classification | None) -> list[str]:
    """분류 하나를 여러 줄의 글로: 범주와 붙인 쪽, 근거 낱말, 근거 문구, 이유, 덧붙이는 말."""
    if classification is None:
        return ["  분류: 아직 붙지 않음"]
    evidence = classification.evidence
    lines = [f"  분류: {classification.category_name} ({classification.category}), 붙인 쪽 {classification.labeler}"]
    if evidence.terms:
        lines.append(f"  근거 낱말: {', '.join(evidence.terms)}")
    if evidence.phrases:
        lines.append(f"  근거 문구: {', '.join(evidence.phrases)}")
    lines.append(f"  이유: {evidence.reason}")
    return lines + [f"  덧붙이는 말: {note}" for note in evidence.notes]


def row_lines(row: ResultRow) -> list[str]:
    """표의 한 줄을 여러 줄의 글로. 첫 줄은 날짜, 회사, 제목이고 나머지는 두 칸 들여 쓴다."""
    document: Document = row.document
    lines = [f"{document.pub_date.isoformat()} {row.company} | {document.title}"]
    if document.source == NEWS_SOURCE:
        lines.append(_tags_line(row.tags))
    lines += classification_lines(row.classification)
    lines.append(f"  원문 주소: {document.source_url or '없음'}")
    return lines
