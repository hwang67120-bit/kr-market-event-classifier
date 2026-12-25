"""문서 제목에 LLM 라벨을 붙인다.

    python -m kmec.pipelines.label_llm --source dart --demo --limit 20
    python -m kmec.pipelines.label_llm --source news
    python -m kmec.pipelines.label_llm --source dart --demo --prompt 2     (근거와 이유도 받는 2판으로)

저장소 폴더에서 실행한다. Ollama가 켜져 있어야 한다.
Ollama 주소와 모델은 configs/base.toml 의 [llm] 에 있다. 컴퓨터마다 다르면 configs/local.toml 에 적는다.

한 건을 붙일 때마다 저장한다. 중간에 끊겨도 붙인 것은 남고, 다시 실행하면 남은 것부터 이어서 한다.

프롬프트의 판은 설정([llm] prompt_version)을 따른다. --prompt 로 이번 실행에만 다른 판을 쓸 수 있다.
판이 다르면 라벨러 이름이 달라서, 같은 문서에 두 판의 라벨이 나란히 남는다.
"""
import argparse
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial

from kmec.domain.categories import PARSE_FAIL, PARSE_FAIL_NAME, CategorySet, load_categories
from kmec.domain.document import SOURCES
from kmec.domain.label import Label
from kmec.domain.settings import LlmSettings, Settings, find_config_dir, load_settings
from kmec.label.llm import LabelPrompt, LlmClient, LlmLabeler, load_prompt
from kmec.label.ollama_client import FixedStartClient, LlmRequestRejected, LlmUnavailable, OllamaClient
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import connect, transaction
from kmec.store.labels import (
    add_label,
    count_documents_without_label,
    count_labels_by_category,
    documents_without_label,
)
from kmec.store.runs import Run, current_commit, last_run, record_run

RUN_KIND = "label_llm"


class ModelNotOnServer(RuntimeError):
    """설정에 적힌 모델이 Ollama에 없다."""


class LlmStopped(RuntimeError):
    """Ollama에서 답을 받지 못해 중간에 멈췄다. 그때까지 붙인 라벨은 저장되어 있다."""


# LLM 쪽 문제로 멈춘 것으로 보는 오류들. 오류로 올리지 않고 '멈춤'으로 알린다
STOPS = (LlmStopped, LlmUnavailable, LlmRequestRejected, ModelNotOnServer)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def answer_token_limit(llm: LlmSettings, prompt: LabelPrompt) -> int:
    """이 프롬프트로 물을 때 답의 최대 길이(토큰). 근거와 이유도 받는 프롬프트는 답이 길어서 더 받는다."""
    return llm.explained_max_output_tokens if prompt.explains else llm.max_output_tokens


def make_llm_client(llm: LlmSettings, max_output_tokens: int | None = None) -> FixedStartClient:
    """설정대로 Ollama에 묻는 것을 만든다. 아직 Ollama에 묻지는 않는다.

    실행 한 번에 하나씩 만든다. 처음 물을 때 모델을 내렸다 올리고 맨 처음 물음을 보내기 때문이다.
    답의 최대 길이를 따로 주지 않으면 설정의 max_output_tokens 를 쓴다.
    """
    server = OllamaClient(llm.base_url, llm.model, num_ctx=llm.num_ctx,
                          max_output_tokens=llm.max_output_tokens if max_output_tokens is None
                          else max_output_tokens,
                          timeout_seconds=llm.timeout_seconds,
                          keep_alive_seconds=llm.keep_alive_seconds)
    return FixedStartClient(server, llm.first_question)


def make_llm_labeler(settings: Settings, categories: CategorySet) -> LlmLabeler:
    """설정대로 LLM 라벨러를 만든다. 아직 Ollama에 묻지는 않는다."""
    llm = settings.llm
    prompt = load_prompt(settings.prompt_file, llm.prompt_version)
    return LlmLabeler(make_llm_client(llm, answer_token_limit(llm, prompt)), prompt, categories)


def require_model(client: LlmClient) -> str:
    """모델이 Ollama에 있는지 보고 그 모델의 지문을 돌려준다. 없으면 ModelNotOnServer."""
    digest = client.model_digest()
    if digest is None:
        raise ModelNotOnServer(f"Ollama에 모델이 없습니다: {client.model}")
    return digest


def ask_until_answered[Answer](ask: Callable[[], Answer], llm: LlmSettings,
                               sleep: Callable[[float], None]) -> Answer:
    """한 건을 묻는다(ask). Ollama에 닿지 못하면 기다렸다가 다시 묻고, 정한 횟수를 넘기면 멈춘다."""
    reason = ""
    for attempt in range(1, llm.attempts + 1):
        try:
            return ask()
        except LlmUnavailable as error:
            reason = str(error)
        if attempt < llm.attempts:
            sleep(llm.retry_wait_seconds)
    raise LlmStopped(f"{llm.attempts}번 물었지만 답을 받지 못했습니다 ({reason}). "
                     "다시 실행하면 남은 것부터 이어서 합니다.")


def _count_for_every_category(conn: sqlite3.Connection, labeler: str,
                              categories: CategorySet) -> dict[str, int]:
    """범주 목록의 순서대로, 0건인 범주도 넣어 돌려준다. 끝에 '답을 읽지 못함'이 붙는다."""
    found = count_labels_by_category(conn, labeler)
    return {key: found.get(key, 0) for key in (*categories.keys, PARSE_FAIL)}


def _run_conditions(llm: LlmSettings, labeler: LlmLabeler, categories: CategorySet,
                    source: str, limit: int | None) -> dict:
    """실행 기록에 남기는 조건. 결과가 달라질 수 있는 것을 모두 적는다."""
    return {"source": source, "labeler": labeler.labeler, "limit": limit, "model": llm.model,
            "prompt_version": labeler.prompt.version,
            "prompt_fingerprint": labeler.prompt.fingerprint,
            "category_version": categories.version, "num_ctx": llm.num_ctx,
            "max_output_tokens": answer_token_limit(llm, labeler.prompt)}


def _save_label(conn: sqlite3.Connection, run: Run, label: Label, created_at: datetime) -> None:
    """라벨 한 건을 바로 저장하고, 실행 기록의 건수를 올린다."""
    with transaction(conn):
        add_label(conn, label, created_at, run.run_id)
    run.counts["labeled"] += 1
    if label.category == PARSE_FAIL:
        run.counts["parse_fail"] += 1


def label_documents_by_llm(settings: Settings, conn: sqlite3.Connection, categories: CategorySet,
                           labeler: LlmLabeler, *, source: str, limit: int | None = None,
                           now: Callable[[], datetime] = _utc_now,
                           sleep: Callable[[float], None] = time.sleep,
                           timer: Callable[[], float] = time.monotonic) -> dict:
    """그 출처의 문서 가운데 이 라벨러의 라벨이 없는 것에 LLM 라벨을 붙인다. limit을 주면 그만큼만."""
    llm = settings.llm
    conditions = _run_conditions(llm, labeler, categories, source, limit)
    with record_run(conn, RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=conditions, clock=now) as run:
        counts = run.counts
        counts.update(labeled=0, parse_fail=0, seconds=0.0)
        # 모델의 지문은 Ollama에 물어야 알 수 있어서, 시작할 때 적는 조건이 아니라 여기에 둔다.
        counts["model_digest"] = require_model(labeler.client)
        started = timer()
        for document in documents_without_label(conn, labeler.labeler, source, limit):
            label = ask_until_answered(partial(labeler.label, document), llm, sleep)
            _save_label(conn, run, label, now())
            counts["seconds"] = round(timer() - started, 2)
        counts["remaining"] = count_documents_without_label(conn, labeler.labeler, source)
        counts["by_category"] = _count_for_every_category(conn, labeler.labeler, categories)
        return dict(counts)


@dataclass(frozen=True, slots=True)
class LlmLabelingResult:
    """LLM 라벨을 한 번 돌린 결과."""
    labeler: str
    counts: dict              # 붙인 건수 등. 멈췄으면 멈추기 전까지의 것
    stop_reason: str | None   # LLM 쪽 문제로 멈췄으면 그 이유. 끝까지 갔으면 None
    prompt_version: int       # 이번에 쓴 프롬프트의 판
    max_output_tokens: int    # 이번에 쓴 답의 최대 길이(토큰)


def run_llm_labeling(settings: Settings, categories: CategorySet, *, source: str,
                     limit: int | None = None) -> LlmLabelingResult:
    """설정대로 라벨러를 만들어 LLM 라벨을 붙인다. 명령과 실행 화면이 함께 쓴다.

    LLM 쪽 문제로 멈추면 오류를 올리지 않고, 멈춘 이유를 결과에 담아 돌려준다.
    """
    labeler = make_llm_labeler(settings, categories)
    asked_with = (labeler.prompt.version, answer_token_limit(settings.llm, labeler.prompt))
    conn = connect(settings.db_file)
    try:
        try:
            counts = label_documents_by_llm(settings, conn, categories, labeler,
                                            source=source, limit=limit)
        except STOPS as error:
            counts_before_stop = last_run(conn, RUN_KIND)["counts"]
            return LlmLabelingResult(labeler.labeler, counts_before_stop, str(error), *asked_with)
        return LlmLabelingResult(labeler.labeler, counts, None, *asked_with)
    finally:
        conn.close()


def _print_report(categories: CategorySet, result: LlmLabelingResult, source: str) -> None:
    labeler, counts = result.labeler, result.counts
    labeled, seconds = counts["labeled"], counts["seconds"]
    per_document = f"건당 {seconds / labeled:.2f}초" if labeled else "건당 시간 없음"
    print(f"[LLM 라벨] 라벨러 {labeler} (범주 {categories.version}판), 출처 {source}")
    print(f"[LLM 라벨] 프롬프트 {result.prompt_version}판, 답의 최대 길이 {result.max_output_tokens}토큰")
    print(f"[LLM 라벨] 이번에 붙인 것 {labeled}건, 그중 답을 읽지 못한 것 {counts['parse_fail']}건, "
          f"아직 안 붙인 것 {counts['remaining']}건")
    print(f"[LLM 라벨] 걸린 시간 {seconds:.1f}초 ({per_document})")
    print("[LLM 라벨] 범주별 건수 (이 라벨러가 지금까지 붙인 것)")
    for key, count in counts["by_category"].items():
        name = PARSE_FAIL_NAME if key == PARSE_FAIL else categories.get(key).name
        print(f"[LLM 라벨]   {name} ({key}): {count}건")


def _print_stop(result: LlmLabelingResult) -> None:
    print(f"[LLM 라벨] 멈춤: {result.stop_reason}")
    print(f"[LLM 라벨] 멈추기 전에 붙여서 저장한 것 {result.counts.get('labeled', 0)}건")


def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.label_llm",
                                     description="문서 제목에 LLM 라벨을 붙입니다.")
    parser.add_argument("--source", required=True, choices=SOURCES,
                        help="어느 출처의 문서에 붙일지 (dart = 공시, news = 뉴스)")
    parser.add_argument("--limit", type=int, default=None,
                        help="이번에 몇 건까지 붙일지 (적지 않으면 남은 것 모두)")
    parser.add_argument("--demo", action="store_true", help="견본 자료에 붙입니다")
    parser.add_argument("--prompt", type=int, default=None,
                        help="이번 실행에만 쓸 프롬프트의 판 (적지 않으면 설정의 판)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    if args.prompt is not None and args.prompt < 1:
        parser.error("--prompt는 1 이상이어야 합니다")
    return args


def _settings_for(args: argparse.Namespace) -> Settings:
    """명령에 적은 대로 고친 설정. 설정 파일은 고치지 않는다."""
    settings = load_settings(find_config_dir())
    if args.demo:
        settings = settings.for_demo()
    if args.prompt is not None:
        settings = replace(settings, llm=replace(settings.llm, prompt_version=args.prompt))
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    settings = _settings_for(args)
    if not settings.prompt_file.is_file():
        print(f"[LLM 라벨] 그 판의 프롬프트 파일이 없습니다: {settings.prompt_file.name}")
        return 2
    categories = load_categories(settings.categories_file)
    result = run_llm_labeling(settings, categories, source=args.source, limit=args.limit)
    if result.stop_reason is not None:
        _print_stop(result)
        return 1
    _print_report(categories, result, args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
