"""실제 제목 함정 검사: 정답 칸을 매겨 둔 실제 뉴스 제목으로 칸 고르기를 잰다 (docs/design.md 20번).

    python -m kmec.pipelines.real_title_traps --traps 1 --answers
    python -m kmec.pipelines.real_title_traps --traps 1 --part seen --wrong
    python -m kmec.pipelines.real_title_traps --traps 1 --part unseen --prompt 2 --save
    python -m kmec.pipelines.real_title_traps --traps 1 --confirm --save

저장소 폴더에서 실행한다. 제목은 실제 자료(data/)의 DB에서 읽기만 하고, DB에는 아무것도 적지 않는다.
받은 제목을 저장소에 올리지 않으므로, 제목은 실행 화면에만 적고 결과 파일에는 문서 번호만 적는다.

- --answers: LLM에 묻지 않고, 매겨 둔 정답을 제목과 함께 보여 준다. 정답이 맞게 매겨졌는지 사람이 볼 때 쓴다.
  "관계없음"이 정답인 제목은 수만 적는다. --answers all 이면 그것도 모두 적는다.
- --part: 잴 쪽. seen = 보는 쪽(프롬프트를 고칠 때 틀린 것을 들여다보는 쪽),
  unseen = 안 보는 쪽(고칠 때 들여다보지 않고 재기만 하는 쪽), all = 둘 다 (기본).
- --prompt: 설정에 적힌 판 대신 이 판의 칸 고르기 프롬프트로 잰다.
- --confirm: 테마 칸으로 간 제목에 테마 확인을 붙여, 확인된 것 가운데 맞는 것이 몇인지도 잰다 (docs/design.md 22번).
  확인하는 모델(configs/base.toml 의 theme.confirm_model)이 Ollama에 있어야 한다.
- --wrong: 틀린 제목을 하나씩 적는다. --confirm 과 함께 쓰면 확인됐는데 정답 칸이 아닌 제목도 적는다.
- --save: 문서별 결과를 results/ 에 적는다.

끝나는 값: 0 = 모두 맞음, 1 = 틀린 것이 있음, 2 = 재지 못함 (Ollama 문제, DB에 제목이 없음, 설정 문제).
"""
import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from kmec.domain.document import Document
from kmec.domain.real_title_traps import (
    PARTS,
    SEEN,
    UNDECIDED,
    UNSEEN,
    InvalidRealTitleTraps,
    RealTitleTrap,
    RealTitleTrapSet,
    load_real_title_traps,
    require_answers_in,
)
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.theme_traps import InvalidThemeTraps, load_theme_traps
from kmec.domain.themes import CONFIRMED, UNRELATED_BUCKET, VERDICT_NAMES, VERDICTS, ThemeGroup
from kmec.label.llm import LlmClient
from kmec.label.ollama_client import FIXED_SEED, THINKS_BEFORE_ANSWERING
from kmec.label.theme_llm import (
    ChoiceQuestion,
    ThemeConfirmer,
    ThemePrompt,
    ask,
    bucket_question,
    load_theme_prompt,
    make_confirmer,
)
from kmec.pipelines.llm_setup import make_llm_client, require_model
from kmec.pipelines.result_files import model_for_file_name, save_record
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.pipelines.theme_traps import STOPS
from kmec.store.clock import kst_day, utc_stamp
from kmec.store.db import connect, get_document
from kmec.store.runs import current_commit

TAG = "[실제 제목 함정]"
RESULT_FOLDER = "real-title-traps"   # results/<날짜>-real-title-traps/ 에 적는다
ALL_PARTS = "all"
ALL_ANSWERS = "all"
PART_NAMES = {SEEN: "보는 쪽", UNSEEN: "안 보는 쪽"}
UNDECIDED_NAME = "답을 정하지 않음"
ALL_RIGHT, SOME_WRONG, NOT_MEASURED = 0, 1, 2


class TitlesNotStored(RuntimeError):
    """이 컴퓨터의 DB에 함정의 제목이 없다."""


# ── 제목 읽기 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class TitledTrap:
    """DB에서 제목을 찾은 함정."""
    trap: RealTitleTrap
    document: Document


def titled_traps(db_file: Path, traps: Sequence[RealTitleTrap]) -> list[TitledTrap]:
    """함정의 문서를 DB에서 찾는다. DB에 없는 문서의 함정은 뺀다. DB에는 아무것도 적지 않는다."""
    if not db_file.is_file():
        raise TitlesNotStored(f"DB가 없습니다: {db_file}")
    conn = connect(db_file)
    try:
        found = [(trap, get_document(conn, trap.doc_id)) for trap in traps]
    finally:
        conn.close()
    titled = [TitledTrap(trap, document) for trap, document in found if document is not None]
    if not titled:
        raise TitlesNotStored("이 컴퓨터의 DB에는 함정의 문서가 하나도 없습니다 (제목을 받은 컴퓨터에서 실행합니다)")
    return titled


# ── 재기 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class TrapOutcome:
    trap: RealTitleTrap
    title: str
    chosen: str                  # LLM이 고른 칸
    verdict: str | None = None   # 테마 확인의 결과. 묻지 않았으면(테마 칸으로 가지 않았거나 --confirm 없이 쟀으면) None

    @property
    def passed(self) -> bool:
        """정답 칸을 골랐는가. 답을 정하지 않은 함정에는 뜻이 없다."""
        return self.chosen == self.trap.answer


@dataclass(frozen=True, slots=True)
class PartResult:
    """한 쪽(보는 쪽 또는 안 보는 쪽)을 잰 결과."""
    part: str
    outcomes: tuple[TrapOutcome, ...]
    seconds_per_title: float

    @property
    def decided(self) -> list[TrapOutcome]:
        """답을 정해 둔 함정의 결과. 점수는 이것으로만 낸다."""
        return [outcome for outcome in self.outcomes if outcome.trap.is_decided]

    @property
    def undecided(self) -> list[TrapOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.trap.is_decided]

    @property
    def unrelated(self) -> list[TrapOutcome]:
        """정답이 "관계없음"인 것."""
        return [outcome for outcome in self.decided if outcome.trap.answer == UNRELATED_BUCKET]

    @property
    def themed(self) -> list[TrapOutcome]:
        """정답이 테마 칸인 것."""
        return [outcome for outcome in self.decided if outcome.trap.answer != UNRELATED_BUCKET]

    @property
    def wrong(self) -> list[TrapOutcome]:
        return [outcome for outcome in self.decided if not outcome.passed]

    def put_in(self, bucket: str) -> list[TrapOutcome]:
        """LLM이 그 칸에 넣은 것 (답을 정해 둔 것만)."""
        return [outcome for outcome in self.decided if outcome.chosen == bucket]

    def answered(self, bucket: str) -> list[TrapOutcome]:
        """정답이 그 칸인 것."""
        return [outcome for outcome in self.decided if outcome.trap.answer == bucket]

    def with_verdict(self, verdict: str) -> list[TrapOutcome]:
        """테마 확인에서 그 결과를 받은 것. 답을 정하지 않은 함정도 넣는다."""
        return [outcome for outcome in self.outcomes if outcome.verdict == verdict]


def right_count(outcomes: Sequence[TrapOutcome]) -> int:
    return sum(outcome.passed for outcome in outcomes)


def any_bucket_question(prompt: ThemePrompt, group: ThemeGroup) -> ChoiceQuestion:
    """칸 고르기 물음. 여기서는 고른 칸만 보므로 찾는 테마는 아무 칸이나 넣는다."""
    return bucket_question(prompt, group, group.names[0])


def measure_part(client: LlmClient, question: ChoiceQuestion, part: str, titled: Sequence[TitledTrap],
                 timer: Callable[[], float] = time.monotonic) -> PartResult:
    """한 쪽의 제목을 하나씩 물어 고른 칸을 모은다."""
    started = timer()
    outcomes = tuple(TrapOutcome(item.trap, item.document.title, ask(client, question, item.document.title))
                     for item in titled)
    return PartResult(part, outcomes, round((timer() - started) / len(titled), 2))


def confirm_part(confirmer: ThemeConfirmer, result: PartResult) -> PartResult:
    """한 쪽에서 테마 칸으로 간 제목에 테마 확인을 붙인다. 고른 칸의 테마를 두고 묻는다."""
    outcomes = tuple(replace(outcome, verdict=confirmer.verdict(outcome.title, outcome.chosen))
                     if outcome.chosen in confirmer.questions else outcome
                     for outcome in result.outcomes)
    return replace(result, outcomes=outcomes)


# ── 실행 화면에 적기 ──────────────────────────────────────────────────────────

def answer_name(answer: str) -> str:
    return UNDECIDED_NAME if answer == UNDECIDED else answer


def _title_line(document: Document) -> str:
    return f"{document.pub_date.isoformat()} {document.corp_name} | {document.title}"


def _counts_text(counts: Counter) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.most_common())


def print_answers(titled: Sequence[TitledTrap], *, with_unrelated: bool) -> None:
    """매겨 둔 정답을 제목과 함께 적는다. LLM에 묻지 않는다."""
    for part in PARTS:
        of_part = [item for item in titled if item.trap.part == part]
        counts = Counter(answer_name(item.trap.answer) for item in of_part)
        print(f"{TAG} {PART_NAMES[part]} {len(of_part)}개: {_counts_text(counts)}")
        for item in of_part:
            if with_unrelated or item.trap.answer != UNRELATED_BUCKET:
                print(f"{TAG}   [{answer_name(item.trap.answer)}] {_title_line(item.document)}")


def _print_part(result: PartResult, choices: Sequence[str], list_wrong: bool) -> None:
    name = PART_NAMES[result.part]
    decided, unrelated, themed = result.decided, result.unrelated, result.themed
    print(f"{TAG} {name}: {len(decided)}개 중 {right_count(decided)}개 맞음 "
          f"(제목 하나에 {result.seconds_per_title:.2f}초)")
    print(f'{TAG}   관계없는 제목: {len(unrelated)}개 중 {right_count(unrelated)}개를 "{UNRELATED_BUCKET}"에 넣음')
    print(f"{TAG}   테마 칸이 정답인 제목: {len(themed)}개 중 {right_count(themed)}개를 맞는 칸에 넣음")
    for bucket in choices:
        put_in = result.put_in(bucket)
        print(f"{TAG}     {bucket}: LLM이 넣은 것 {len(put_in)}개, 그중 맞은 것 {right_count(put_in)}개, "
              f"정답이 이 칸인 것 {len(result.answered(bucket))}개")
    if result.undecided:
        chosen = Counter(outcome.chosen for outcome in result.undecided)
        print(f"{TAG}   {UNDECIDED_NAME} {len(result.undecided)}개 (점수에 넣지 않음) — 고른 칸: {_counts_text(chosen)}")
    if list_wrong:
        for outcome in result.wrong:
            print(f"{TAG}   틀림 — 정답 {outcome.trap.answer}, 고른 칸 {outcome.chosen}: {outcome.title}")


def _print_confirmed_part(result: PartResult, confirm_model: str, list_wrong: bool) -> None:
    """테마 확인의 결과별로, 그 가운데 정답 칸으로 간 것이 몇인지 적는다."""
    asked = [outcome for outcome in result.outcomes if outcome.verdict is not None]
    print(f"{TAG}   테마 확인 (확인하는 모델 {confirm_model}): 테마 칸으로 간 {len(asked)}개에 물음")
    for verdict in VERDICTS:
        of_verdict = result.with_verdict(verdict)
        decided = [outcome for outcome in of_verdict if outcome.trap.is_decided]
        right = right_count(decided)
        print(f"{TAG}     {VERDICT_NAMES[verdict]} {len(of_verdict)}개 = 정답 칸 {right} + 정답이 아닌 칸 "
              f"{len(decided) - right} + {UNDECIDED_NAME} {len(of_verdict) - len(decided)}")
    if list_wrong:
        for outcome in result.with_verdict(CONFIRMED):
            if outcome.trap.is_decided and not outcome.passed:
                print(f"{TAG}   확인됐는데 틀림 — 정답 {outcome.trap.answer}, 고른 칸 {outcome.chosen}: {outcome.title}")


# ── 결과 파일 ─────────────────────────────────────────────────────────────────

def _outcome_record(outcome: TrapOutcome) -> dict:
    """제목 하나의 결과. 받은 제목은 저장소에 올리지 않으므로 문서 번호만 적는다."""
    record = {"doc_id": outcome.trap.doc_id, "answer": outcome.trap.answer, "chosen": outcome.chosen}
    if outcome.verdict is not None:
        record["verdict"] = outcome.verdict
    return record


def _part_record(result: PartResult) -> dict:
    return {
        "part": result.part, "right": right_count(result.decided), "total": len(result.decided),
        "unrelated_right": right_count(result.unrelated), "unrelated_total": len(result.unrelated),
        "themed_right": right_count(result.themed), "themed_total": len(result.themed),
        "seconds_per_title": result.seconds_per_title,
        "outcomes": [_outcome_record(outcome) for outcome in result.outcomes],
    }


def result_file(results_dir: Path, day: str, traps_number: int, model: str, prompt_version: int,
                parts: Sequence[str], confirmed: bool = False) -> Path:
    name = (f"traps{traps_number}-{model_for_file_name(model)}-p{prompt_version}-{'-'.join(parts)}"
            f"{'-confirm' if confirmed else ''}.json")
    return results_dir / f"{day}-{RESULT_FOLDER}" / name


def _conditions(settings: Settings, traps_file: Path, missing: int, model_digest: str,
                prompt: ThemePrompt, now: datetime) -> dict:
    """결과가 달라질 수 있는 것을 모두 적는다."""
    llm = settings.llm
    return {
        "measured_at": utc_stamp(now), "code_commit": current_commit(settings.repo_dir),
        "traps_file": traps_file.name, "documents_not_in_db": missing,
        "model": llm.model, "model_digest": model_digest, "num_ctx": llm.num_ctx,
        "max_output_tokens": llm.max_output_tokens, "seed": FIXED_SEED,
        "think": THINKS_BEFORE_ANSWERING,
        "bucket_prompt": {"version": prompt.version, "fingerprint": prompt.fingerprint},
    }


def _confirming_conditions(confirmer: ThemeConfirmer, model_digest: str) -> dict:
    """테마 확인도 쟀을 때 조건에 더 적는 것."""
    return {"confirm_model": confirmer.client.model, "confirm_model_digest": model_digest,
            "yes_no_prompt": {"version": confirmer.prompt.version, "fingerprint": confirmer.prompt.fingerprint}}


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class LoadedTraps:
    """잴 준비가 된 것: 함정 한 벌, 칸, DB에서 제목을 찾은 함정."""
    traps_file: Path
    trap_set: RealTitleTrapSet
    group: ThemeGroup
    titled: tuple[TitledTrap, ...]

    @property
    def missing(self) -> int:
        """DB에 문서가 없어 재지 못하는 함정의 수."""
        return len(self.trap_set.traps) - len(self.titled)


def load_traps(settings: Settings, traps_number: int) -> LoadedTraps:
    traps_file = settings.real_title_traps_file(traps_number)
    if not traps_file.is_file():
        raise InvalidSettings(f"그 번호의 실제 제목 함정 파일이 없습니다: {traps_file}")
    trap_set = load_real_title_traps(traps_file)
    themes_file = settings.theme_traps_file(trap_set.themes_from_traps)
    if not themes_file.is_file():
        raise InvalidSettings(f"칸을 읽어 올 테마 함정 파일이 없습니다: {themes_file}")
    group = load_theme_traps(themes_file).group
    require_answers_in(trap_set, group.choices)
    return LoadedTraps(traps_file, trap_set, group, tuple(titled_traps(settings.db_file, trap_set.traps)))


def _print_start(loaded: LoadedTraps) -> None:
    sizes = ", ".join(f"{PART_NAMES[part]} {len(loaded.trap_set.of_part(part))}" for part in PARTS)
    print(f"{TAG} {loaded.traps_file.name}: 함정 {len(loaded.trap_set.traps)}개 ({sizes}), "
          f"DB에 없어 재지 못하는 것 {loaded.missing}개")


def _open_confirmer(settings: Settings, group: ThemeGroup) -> ThemeConfirmer:
    yes_no_prompt = load_theme_prompt(settings.theme_yes_no_prompt_file, settings.theme.yes_no_prompt_version)
    return make_confirmer(make_llm_client(settings.confirm_llm), yes_no_prompt, group)


def run_real_title_traps(settings: Settings, traps_number: int, *, parts: Sequence[str], list_wrong: bool,
                         save: bool, confirm: bool = False,
                         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """실제 제목 함정을 재고, 실행 화면에 적고, 끝나는 값을 돌려준다. LLM 쪽 문제는 STOPS로 올린다."""
    loaded = load_traps(settings, traps_number)
    prompt = load_theme_prompt(settings.theme_bucket_prompt_file, settings.theme.bucket_prompt_version)
    client = make_llm_client(settings.llm)
    model_digest = require_model(client)
    # 확인하는 모델이 Ollama에 없으면 재기 전에 멈추도록, 물을 것을 먼저 만들어 둔다.
    confirmer = _open_confirmer(settings, loaded.group) if confirm else None
    confirm_model_digest = require_model(confirmer.client) if confirmer else None
    _print_start(loaded)
    print(f"{TAG} 모델 {client.model}, 칸 고르기 프롬프트 {prompt.version}판")

    question = any_bucket_question(prompt, loaded.group)
    ask(client, question, loaded.titled[0].document.title)   # 모델을 메모리에 올리는 시간이 재는 데 들어가지 않게 한 번 먼저 묻는다
    results = []
    for part in parts:
        of_part = [item for item in loaded.titled if item.trap.part == part]
        if not of_part:
            print(f"{TAG} {PART_NAMES[part]}: 잴 제목이 없음")
            continue
        results.append(measure_part(client, question, part, of_part))
    if confirmer:   # 모델을 한 번만 바꾸도록, 칸을 고르는 모델로 모든 쪽을 잰 뒤에 묻는다
        results = [confirm_part(confirmer, result) for result in results]
    for result in results:
        _print_part(result, loaded.group.choices, list_wrong)
        if confirmer:
            _print_confirmed_part(result, confirmer.client.model, list_wrong)
    if save and results:
        moment = now()
        path = result_file(settings.results_dir, kst_day(moment).isoformat(), traps_number, client.model,
                           prompt.version, [result.part for result in results], confirm)
        conditions = _conditions(settings, loaded.traps_file, loaded.missing, model_digest, prompt, moment)
        if confirmer:
            conditions |= _confirming_conditions(confirmer, confirm_model_digest)
        save_record({"conditions": conditions, "parts": [_part_record(result) for result in results]}, path)
        print(f"{TAG} 문서별 결과를 적은 곳: {path.relative_to(settings.repo_dir).as_posix()}")
    if not results:
        return NOT_MEASURED
    return SOME_WRONG if any(result.wrong for result in results) else ALL_RIGHT


def run_show_answers(settings: Settings, traps_number: int, *, with_unrelated: bool) -> int:
    """매겨 둔 정답을 제목과 함께 실행 화면에 적는다. LLM에 묻지 않는다."""
    loaded = load_traps(settings, traps_number)
    _print_start(loaded)
    print_answers(loaded.titled, with_unrelated=with_unrelated)
    return ALL_RIGHT


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.real_title_traps",
        description="정답 칸을 매겨 둔 실제 뉴스 제목(실제 제목 함정)으로 칸 고르기를 잽니다.")
    parser.add_argument("--traps", type=int, required=True, metavar="번호",
                        help="잴 실제 제목 함정의 번호 (configs/real_title_traps_<번호>.toml)")
    parser.add_argument("--answers", nargs="?", const="", default=None, metavar=ALL_ANSWERS,
                        help='LLM에 묻지 않고, 매겨 둔 정답을 제목과 함께 보여 줍니다. '
                             f'"{ALL_ANSWERS}"을 붙이면 "{UNRELATED_BUCKET}"이 정답인 제목도 모두 적습니다')
    parser.add_argument("--part", choices=(*PARTS, ALL_PARTS), default=ALL_PARTS,
                        help=f"잴 쪽. {SEEN} = 보는 쪽, {UNSEEN} = 안 보는 쪽, {ALL_PARTS} = 둘 다 (기본)")
    parser.add_argument("--prompt", type=int, default=None, metavar="판",
                        help="설정에 적힌 판 대신 이 판의 칸 고르기 프롬프트로 잽니다")
    parser.add_argument("--model", default=None, help="설정에 적힌 모델 대신 이 모델로 잽니다")
    parser.add_argument("--confirm", action="store_true",
                        help="테마 칸으로 간 제목에 테마 확인을 붙여, 확인된 것 가운데 맞는 것도 잽니다")
    parser.add_argument("--wrong", action="store_true", help="틀린 제목을 하나씩 적습니다")
    parser.add_argument("--save", action="store_true", help="문서별 결과를 results/ 에 적습니다 (제목은 적지 않음)")
    return parser.parse_args(argv)


def _settings_for(settings: Settings, args: argparse.Namespace) -> Settings:
    """명령에 적은 모델과 프롬프트 판을 설정에 반영한다."""
    if args.model is not None:
        settings = replace(settings, llm=replace(settings.llm, model=args.model))
    if args.prompt is not None:
        settings = replace(settings, theme=replace(settings.theme, bucket_prompt_version=args.prompt))
        if not settings.theme_bucket_prompt_file.is_file():
            raise InvalidSettings(f"그 판의 칸 고르기 프롬프트 파일이 없습니다: {settings.theme_bucket_prompt_file}")
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = load_settings(find_config_dir())
    try:
        if args.answers is not None:
            if args.answers not in ("", ALL_ANSWERS):
                raise InvalidSettings(f'--answers 뒤에는 "{ALL_ANSWERS}"만 붙일 수 있습니다: {args.answers!r}')
            return run_show_answers(settings, args.traps, with_unrelated=args.answers == ALL_ANSWERS)
        parts = PARTS if args.part == ALL_PARTS else (args.part,)
        return run_real_title_traps(_settings_for(settings, args), args.traps, parts=parts,
                                    list_wrong=args.wrong, save=args.save, confirm=args.confirm)
    except (InvalidSettings, InvalidThemeTraps, InvalidRealTitleTraps, TitlesNotStored) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return NOT_MEASURED
    except STOPS as error:
        print(f"{TAG} 재지 못함: {error}")
        return NOT_MEASURED


if __name__ == "__main__":
    sys.exit(main())
