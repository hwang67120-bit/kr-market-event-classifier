"""쉬운 설명: 범주나 낱말의 뜻을 쉬운 설명 사전에서 찾아 보여 준다 (docs/design.md 27번의 조각 가-4).

    python -m kmec.pipelines.explain_word 유상증자
    python -m kmec.pipelines.explain_word 배당·자사주 소송 양자컴퓨터

저장소 폴더에서 실행한다. 공시·뉴스 도우미가 쓰는 도구 "쉬운 설명"과 그것을 손으로 돌려 보는 명령이다.

- 설명은 사전(configs/explanations.toml)에 미리 써 둔 글만 보여 준다. LLM에 묻지 않고 새로 지어내지 않는다.
- 사전에는 범주마다 설명이 하나씩 있다. 낱말을 물으면 그 낱말이 이름이나 설명 글에 나오는 범주의 설명을 보여 준다.
- 사전에 없는 말이면 없다고 답한다. 범주 여럿에 나오는 낱말이면 범주 이름만 알려 주고 설명은 고르지 않는다.
- 저장된 자료(data/)를 읽지도 쓰지도 않는다. 인터넷을 쓰지 않는다.
- 설명마다 출처와, 출처를 어디까지 확인했는지를 함께 보여 준다.

끝나는 값: 0 = 찾아 봤음(사전에 없어도), 2 = 실행할 수 없음.
"""
import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from kmec.domain.categories import Category, CategorySet, InvalidCategories, load_categories
from kmec.domain.explanation_lookup import InvalidWord, WordLookup, checked_word, look_up_word
from kmec.domain.explanations import (
    SOURCE_CHECK_NAMES,
    Explanation,
    ExplanationSet,
    InvalidExplanations,
    load_explanations,
)
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.pipelines.text_streams import use_utf8_streams

TAG = "[쉬운 설명]"
LOOKED_UP, CANNOT_RUN = 0, 2
REWRITTEN_NOTE = "설명은 출처를 읽고 쉬운 말로 다시 쓴 것이라 뜻이 조금 다를 수 있습니다. 정확한 뜻은 출처를 보세요."


# ── 도구 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class EasyDictionary:
    """읽어 둔 쉬운 설명 사전. 말을 여러 개 물어도 파일은 한 번만 읽는다."""
    categories: CategorySet
    explanations: ExplanationSet

    def look_up(self, written: str) -> WordLookup:
        return look_up_word(written, self.explanations, self.categories)


def open_dictionary(settings: Settings) -> EasyDictionary:
    categories = load_categories(settings.categories_file)
    return EasyDictionary(categories, load_explanations(settings.explanations_file, categories))


def explain_word(settings: Settings, written: str) -> WordLookup:
    """도구 "쉬운 설명": 적어 넣은 범주나 낱말 하나를 사전에서 찾아 돌려준다."""
    return open_dictionary(settings).look_up(written)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _names(categories: Sequence[Category]) -> str:
    return ", ".join(category.name for category in categories)


def found_text(lookup: WordLookup, all_categories: CategorySet) -> str:
    """사전에서 무엇을 찾았는지 알리는 한 줄."""
    if lookup.names_a_category:
        return f'범주 "{lookup.category.name}"의 설명입니다.'
    if lookup.explanation is not None:
        return (f'이 낱말은 범주 "{lookup.category.name}"의 이름이나 쉬운 설명에 나옵니다. '
                "낱말 하나만의 설명은 사전에 없어, 그 범주의 설명을 보여 줍니다.")
    if lookup.categories:
        return (f"이 낱말은 범주 {len(lookup.categories)}개의 이름이나 쉬운 설명에 나옵니다 ({_names(lookup.categories)}). "
                "어느 범주를 묻는지 가릴 수 없어 설명을 보여 주지 않습니다. 범주 이름으로 다시 물어 주세요.")
    return ("쉬운 설명 사전에 없는 말입니다. 뜻을 지어내어 답하지 않습니다. "
            f"사전에 있는 범주: {_names(all_categories.categories)}")


def explanation_lines(category: Category, explanation: Explanation, sources_read_on: date) -> list[str]:
    """범주 하나의 설명을 여러 줄의 글로: 범주, 쉬운 설명, 예시, 출처를 어디까지 확인했는지, 출처."""
    lines = [f"  범주: {category.name} ({category.key})",
             f"  쉬운 설명: {explanation.easy}",
             f"  예시 (지어낸 제목): {explanation.example}",
             f"  출처 확인: {SOURCE_CHECK_NAMES[explanation.source_check]}"]
    if explanation.source_note:
        lines.append(f"  출처 메모: {explanation.source_note}")
    lines += [f"  출처: {source.name} | {source.url}" for source in explanation.sources]
    if explanation.sources:
        lines.append(f"  출처를 읽은 날: {sources_read_on.isoformat()}")
    return lines


def report_lines(lookup: WordLookup, dictionary: EasyDictionary) -> list[str]:
    """물은 말 하나의 결과를 실행 화면에 적을 줄들로."""
    lines = [f"{TAG} 물은 말: {lookup.word}", f"{TAG} {found_text(lookup, dictionary.categories)}"]
    if lookup.explanation is None:
        return lines
    return lines + explanation_lines(lookup.category, lookup.explanation, dictionary.explanations.sources_read_on)


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.explain_word",
        description="범주나 낱말의 뜻을 쉬운 설명 사전에서 찾아 보여 줍니다. 사전에 없으면 없다고 답합니다.")
    parser.add_argument("words", nargs="+", metavar="말",
                        help="찾을 범주 이름이나 낱말. 여러 개를 적을 수 있습니다 (예: 유상증자 배당·자사주)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        words = [checked_word(written) for written in args.words]
        dictionary = open_dictionary(load_settings(find_config_dir()))
    except (InvalidSettings, InvalidCategories, InvalidExplanations, InvalidWord) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return CANNOT_RUN
    explanations = dictionary.explanations
    print(f"{TAG} 쉬운 설명 사전 {explanations.version}판 (범주 {len(explanations.explanations)}개의 설명)")
    lookups = [dictionary.look_up(word) for word in words]
    for lookup in lookups:
        print("\n".join(report_lines(lookup, dictionary)))
    if any(lookup.explanation is not None for lookup in lookups):
        print(f"{TAG} {REWRITTEN_NOTE}")
    return LOOKED_UP


if __name__ == "__main__":
    sys.exit(main())
