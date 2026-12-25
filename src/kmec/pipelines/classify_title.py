"""제목 분류: 적어 넣은 제목에 범주와 분류 근거를 붙여 보여 준다 (docs/design.md 27번의 조각 가-3).

    python -m kmec.pipelines.classify_title "주요사항보고서(유상증자결정)"
    python -m kmec.pipelines.classify_title --prompt 2 "주요사항보고서(유상증자결정)"
    python -m kmec.pipelines.classify_title --rule-only "단일판매ㆍ공급계약체결" "현금ㆍ현물배당결정"

저장소 폴더에서 실행한다. 공시·뉴스 도우미가 쓰는 도구 "제목 분류"와 그것을 손으로 돌려 보는 명령이다.

- 제목마다 두 쪽이 범주를 붙인다: 규칙(제목에 든 낱말로 정함)과 LLM(Ollama의 모델에 물음).
- 저장하지 않는다. 저장된 자료(data/)를 읽지도 쓰지도 않고, 물은 것을 어디에도 적어 두지 않는다.
- 붙이는 방법은 저장된 문서에 라벨을 붙일 때(label_rules, label_llm)와 같은 코드다.
- 두 쪽의 범주가 다르면 다르다고 적는다. 어느 쪽이 옳은지는 정하지 않는다.
- Ollama가 꺼져 있거나 모델이 없으면 규칙의 분류만 보여 주고, LLM에는 묻지 못했다고 적는다.
- --rule-only: LLM에 묻지 않는다. Ollama가 없어도 된다.
- --prompt: 설정에 적힌 판 대신 이 판의 프롬프트로 묻는다. 2판은 근거와 이유도 받는다.

끝나는 값: 0 = 분류함, 1 = 규칙으로만 분류함(LLM에 묻지 못함), 2 = 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace

from kmec.domain.categories import PARSE_FAIL, CategorySet, InvalidCategories, load_categories
from kmec.domain.result_row import Classification
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.label.classification import classification_of
from kmec.label.llm import InvalidPrompt, LlmLabeler
from kmec.label.rules import InvalidRules, RuleSet, load_rules
from kmec.pipelines.label_llm import STOPS, make_llm_labeler, require_model
from kmec.pipelines.row_text import classification_lines
from kmec.pipelines.text_streams import use_utf8_streams

TAG = "[제목 분류]"
TYPED_TITLE_ID = "typed-title"   # 저장된 문서가 아닌, 적어 넣은 제목에 붙이는 라벨의 문서 번호 자리
MAX_TITLE_CHARS = 300            # 이보다 긴 글은 제목으로 보지 않는다
CLASSIFIED, ONLY_BY_RULE, CANNOT_RUN = 0, 1, 2


class InvalidTitle(ValueError):
    """분류할 제목이 아니다 (비어 있거나 너무 길다)."""


def one_line(title: str) -> str:
    """제목을 한 줄로: 줄바꿈과 겹친 빈칸을 빈칸 하나로 바꾼다."""
    return " ".join(title.split())


def checked_title(written: str) -> str:
    """적어 넣은 글을 한 줄의 제목으로. 비어 있거나 너무 길면 InvalidTitle."""
    title = one_line(written)
    if not title:
        raise InvalidTitle("제목이 비어 있습니다")
    if len(title) > MAX_TITLE_CHARS:
        raise InvalidTitle(f"제목이 너무 깁니다 ({len(title)}자). {MAX_TITLE_CHARS}자까지 받습니다")
    return title


# ── 도구 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class TitleClassified:
    """제목 하나를 분류한 결과."""
    title: str
    by_rule: Classification
    by_llm: Classification | None     # LLM에 묻지 않았거나 묻지 못했으면 None
    llm_stop_reason: str | None       # LLM에 물으려 했지만 묻지 못했으면 그 이유

    @property
    def sides_agree(self) -> bool | None:
        """규칙과 LLM의 범주가 같은가. LLM의 범주가 없으면(묻지 않음, 묻지 못함, 답을 읽지 못함) None."""
        if self.by_llm is None or self.by_llm.category == PARSE_FAIL:
            return None
        return self.by_llm.category == self.by_rule.category


@dataclass(slots=True)
class TitleClassifier:
    """제목을 분류하는 것. 실행 한 번에 하나를 열어 제목 여러 개에 쓴다."""
    categories: CategorySet
    rules: RuleSet
    llm_labeler: LlmLabeler | None    # LLM에 묻지 않기로 했으면 None
    _llm_stop_reason: str | None = None   # LLM에 한 번 묻지 못했으면 그 이유. 그 뒤로는 다시 묻지 않는다

    def classify(self, written: str) -> TitleClassified:
        """제목 하나에 범주와 분류 근거를 붙인다. 저장하지 않는다."""
        title = checked_title(written)
        by_rule = classification_of(title, self.rules.label_title(TYPED_TITLE_ID, title), self.categories)
        return TitleClassified(title, by_rule, self._classification_by_llm(title), self._llm_stop_reason)

    def _classification_by_llm(self, title: str) -> Classification | None:
        if self.llm_labeler is None or self._llm_stop_reason is not None:
            return None
        try:
            label = self.llm_labeler.label_title(TYPED_TITLE_ID, title)
        except STOPS as error:
            self._llm_stop_reason = str(error)
            return None
        return classification_of(title, label, self.categories)


def open_title_classifier(settings: Settings, *, use_llm: bool = True) -> TitleClassifier:
    """설정대로 제목을 분류하는 것을 연다. 저장된 자료는 열지 않는다.

    LLM을 쓰면 모델이 Ollama에 있는지 먼저 본다. 꺼져 있거나 모델이 없으면 그 이유를 담아 두고 규칙만 쓴다.
    """
    categories = load_categories(settings.categories_file)
    rules = load_rules(settings.rules_file, categories)
    if not use_llm:
        return TitleClassifier(categories, rules, None)
    labeler = make_llm_labeler(settings, categories)
    try:
        require_model(labeler.client)
    except STOPS as error:
        return TitleClassifier(categories, rules, labeler, str(error))
    return TitleClassifier(categories, rules, labeler)


def classify_title(settings: Settings, written: str, *, use_llm: bool = True) -> TitleClassified:
    """도구 "제목 분류": 적어 넣은 제목 하나에 범주와 분류 근거를 붙여 돌려준다."""
    return open_title_classifier(settings, use_llm=use_llm).classify(written)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def agreement_text(classified: TitleClassified) -> str | None:
    """규칙과 LLM의 범주를 견준 한 줄. 견줄 수 없으면 None."""
    agree = classified.sides_agree
    if agree is None:
        return None
    if agree:
        return f"규칙과 LLM의 범주가 같습니다 ({classified.by_rule.category_name})"
    return (f"규칙과 LLM의 범주가 다릅니다 (규칙: {classified.by_rule.category_name}, "
            f"LLM: {classified.by_llm.category_name}). 어느 쪽이 옳은지는 사람이 봐야 합니다")


def report_lines(classified: TitleClassified, *, asked_llm: bool) -> list[str]:
    """제목 하나의 결과를 실행 화면에 적을 줄들로."""
    lines = [f"{TAG} 제목: {classified.title}", f"{TAG} 규칙이 붙인 것"]
    lines += classification_lines(classified.by_rule)
    if not asked_llm:
        return lines
    if classified.by_llm is None:
        return lines + [f"{TAG} LLM에 묻지 못함: {classified.llm_stop_reason}"]
    lines.append(f"{TAG} LLM이 붙인 것")
    lines += classification_lines(classified.by_llm)
    agreement = agreement_text(classified)
    return lines if agreement is None else lines + [f"{TAG} {agreement}"]


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.classify_title",
        description="적어 넣은 제목에 범주와 분류 근거를 붙여 보여 줍니다. 저장하지 않습니다.")
    parser.add_argument("titles", nargs="+", metavar="제목", help="분류할 제목. 여러 개를 적을 수 있습니다")
    parser.add_argument("--rule-only", action="store_true", help="규칙으로만 분류합니다. LLM에 묻지 않습니다")
    parser.add_argument("--prompt", type=int, default=None, metavar="판",
                        help="설정에 적힌 판 대신 이 판의 프롬프트로 묻습니다 (2판은 근거와 이유도 받음)")
    return parser.parse_args(argv)


def _settings_for(args: argparse.Namespace) -> Settings:
    """명령에 적은 대로 고친 설정. 설정 파일은 고치지 않는다."""
    settings = load_settings(find_config_dir())
    if args.prompt is not None:
        settings = replace(settings, llm=replace(settings.llm, prompt_version=args.prompt))
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    asked_llm = not args.rule_only
    try:
        titles = [checked_title(written) for written in args.titles]
        classifier = open_title_classifier(_settings_for(args), use_llm=asked_llm)
    except (InvalidSettings, InvalidCategories, InvalidRules, InvalidPrompt, InvalidTitle) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return CANNOT_RUN
    if classifier.llm_labeler is not None:
        print(f"{TAG} 모델 {classifier.llm_labeler.client.model}, 프롬프트 {classifier.llm_labeler.prompt.version}판")
    results = [classifier.classify(title) for title in titles]
    for classified in results:
        print("\n".join(report_lines(classified, asked_llm=asked_llm)))
    missed_llm = asked_llm and any(classified.by_llm is None for classified in results)
    return ONLY_BY_RULE if missed_llm else CLASSIFIED


if __name__ == "__main__":
    sys.exit(main())
