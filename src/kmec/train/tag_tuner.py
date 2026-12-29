"""작은 모델을 태그 정답으로 미세 조정하고, 그 모델에 제목을 묻는다 (docs/design.md 29번).

미세 조정: 이미 만들어진 모델을 내 자료로 조금 더 학습시키는 것.
방식은 QLoRA다. 모델을 4비트로 줄여 그래픽카드에 올리고, 모델에 덧붙인 작은 부분(어댑터)만 학습한다.
모델 자체는 바뀌지 않고, 학습한 것은 어댑터 파일에만 남는다.

torch, transformers, peft, bitsandbytes 를 쓴다. 이 라이브러리들은 학습용 실행 환경(.venv-train)에만 있다.
그래서 함수 안에서 불러온다. 그 라이브러리가 없는 실행 환경에서도 이 모듈을 읽어 들일 수는 있고,
모델을 열려 할 때 TuningLibrariesMissing 이 난다.

인터넷에서 받는 것은 fetch_base_model 하나뿐이다. 나머지는 받아 둔 것만 열고, 없으면 받지 않고 멈춘다.
"""
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kmec.domain.tag_tuning import TuningExample, answer_for, instruction_for, question_for
from kmec.domain.tags import TagSet

IGNORED_LABEL = -100       # 이 값을 적은 자리는 학습할 때 맞고 틀림을 따지지 않는다 (torch가 정한 값)
MAX_GRADIENT_NORM = 0.3    # 한 번에 고치는 크기의 상한. QLoRA 논문(arXiv 2305.14314)이 쓴 값
# 어댑터를 덧붙일 자리: 모델의 층마다 있는 일곱 가지 행렬 모두 (QLoRA 논문이 권한 대로)
ADAPTED_PARTS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class TuningLibrariesMissing(RuntimeError):
    """학습에 쓰는 라이브러리가 이 실행 환경에 없다."""


class SmallModelNotFetched(RuntimeError):
    """모델이나 어댑터 파일이 이 컴퓨터에 없다."""


@dataclass(frozen=True, slots=True)
class TuningPlan:
    """무엇을 어떻게 학습할지. 결과가 달라질 수 있는 값을 모두 여기에 둔다."""
    base_model: str          # 바탕이 되는 모델의 이름 (Hugging Face에 올라 있는 이름)
    revision: str            # 그 모델의 판. 이름이 같아도 판이 다르면 다른 모델이다
    rank: int                # 어댑터의 크기. 클수록 더 많이 배울 수 있고 더 느리다
    alpha: int               # 어댑터가 낸 값을 모델에 얼마나 세게 더할지
    dropout: float           # 학습할 때 어댑터의 입력을 무작위로 가리는 비율. 외우기만 하는 것을 줄인다
    learning_rate: float     # 한 번에 얼마나 크게 고칠지
    epochs: int              # 학습 자료를 처음부터 끝까지 몇 번 볼지 (한 번이 1에폭)
    batch_size: int          # 한 번에 함께 보는 제목 수
    seed: int                # 무작위로 정하는 것들의 씨앗. 같으면 같은 순서로 학습한다
    max_answer_tokens: int   # 물을 때 받는 답의 최대 길이(토큰)


def _libraries() -> tuple[Any, Any, Any]:
    try:
        import bitsandbytes  # noqa: F401  (4비트로 줄여 올릴 때 transformers가 찾는다)
        import peft
        import torch
        import transformers
    except ImportError as error:
        raise TuningLibrariesMissing(
            f"학습에 쓰는 라이브러리가 없습니다 ({error.name}). 학습용 실행 환경(.venv-train)의 파이썬으로 실행합니다") from None
    return torch, transformers, peft


class SmallModel:
    """그래픽카드에 올린 작은 모델. 제목을 물을 수 있고, 어댑터를 덧붙여 학습할 수 있다.

    open_small_model 로 만든다.
    """

    def __init__(self, model: Any, tokenizer: Any, tag_set: TagSet, plan: TuningPlan) -> None:
        self._model, self._tokenizer, self._tag_set, self._plan = model, tokenizer, tag_set, plan
        self._instruction = instruction_for(tag_set)

    # ── 묻기 ──────────────────────────────────────────────────────────────────

    def answer(self, title: str) -> str:
        """제목 하나를 묻고 모델이 쓴 답의 원문을 돌려준다. 늘 가장 확률이 높은 글자만 골라, 같은 모델은 같은 답을 낸다."""
        torch, _, _ = _libraries()
        asked = torch.tensor([self._question_ids(title)], device=self._model.device)
        self._model.eval()
        with torch.no_grad():
            written = self._model.generate(
                input_ids=asked, attention_mask=torch.ones_like(asked),
                max_new_tokens=self._plan.max_answer_tokens, do_sample=False,
                use_cache=True,   # 앞에서 한 계산을 이어 쓴다. 학습을 준비할 때 꺼지므로 물을 때 다시 켠다
                # 모델에 딸려 온 기본값(같은 낱말을 다시 쓰지 못하게 누르는 값 등)을 끈다. 태그 이름은 지시문에 이미 나온다
                repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                pad_token_id=self._tokenizer.pad_token_id)
        return self._tokenizer.decode(written[0, asked.shape[1]:], skip_special_tokens=True)

    def _question_ids(self, title: str) -> list[int]:
        """지시문과 물음을 모델이 읽는 대화 틀에 넣어 토큰으로 바꾼 것. 답이 시작될 자리에서 끝난다."""
        messages = [{"role": "system", "content": self._instruction},
                    {"role": "user", "content": question_for(title)}]
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    def title_vector(self, title: str) -> list[float]:
        """제목의 문장 벡터: 제목만 모델에 넣었을 때 마지막 층이 토큰마다 낸 값의 평균. 지시문은 넣지 않는다.

        글을 쓰게 하지 않고 모델의 속 계산만 가져온다. 작은 분류 모델이 이것을 입력으로 쓴다 (kmec.train.tag_classifier).
        어댑터를 덧붙이지 않은 모델에서만 쓴다.
        """
        torch, _, _ = _libraries()
        asked = torch.tensor([self._tokenizer(title, add_special_tokens=False)["input_ids"]], device=self._model.device)
        body = getattr(self._model, self._model.base_model_prefix)   # 토큰 점수를 내기 전까지의 속 계산
        self._model.eval()
        with torch.no_grad():
            inner = body(input_ids=asked, attention_mask=torch.ones_like(asked)).last_hidden_state
        return inner[0].float().mean(dim=0).tolist()

    # ── 학습 ──────────────────────────────────────────────────────────────────

    def tune(self, examples: Sequence[TuningExample], after_epoch: Callable[[int, float, float], None]) -> None:
        """새 어댑터를 덧붙여 학습한다. 에폭이 끝날 때마다 after_epoch(에폭, 평균 손실, 걸린 초)를 부른다.

        평균 손실은 모델의 답이 정답에서 얼마나 먼지를 나타내는 값이고, 작을수록 가깝다.
        after_epoch 안에서 answer 로 물어 볼 수 있고 save_adapter 로 그때의 어댑터를 남길 수 있다.
        """
        torch, _, peft = _libraries()
        plan = self._plan
        torch.manual_seed(plan.seed)      # 어댑터의 처음 값을 정하는 씨앗
        # use_gradient_checkpointing=True: 층마다의 중간 계산을 들고 있지 않고, 필요할 때 다시 계산한다.
        # 조금 느려지지만 끄면 제목 8개 한 덩어리에 그래픽카드 메모리 17GB가 든다 (docs/design.md 29번)
        prepared = peft.prepare_model_for_kbit_training(self._model, use_gradient_checkpointing=True)
        self._model = peft.get_peft_model(prepared, peft.LoraConfig(
            r=plan.rank, lora_alpha=plan.alpha, lora_dropout=plan.dropout,
            target_modules=list(ADAPTED_PARTS), task_type="CAUSAL_LM"))
        learned = [weight for weight in self._model.parameters() if weight.requires_grad]
        optimizer = torch.optim.AdamW(learned, lr=plan.learning_rate)
        for epoch in range(1, plan.epochs + 1):
            started = time.monotonic()
            order = list(examples)
            random.Random(plan.seed + epoch).shuffle(order)
            losses = []
            self._model.train()
            for start in range(0, len(order), plan.batch_size):
                batch = self._training_batch(order[start:start + plan.batch_size])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = self._answer_loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learned, MAX_GRADIENT_NORM)
                optimizer.step()
                optimizer.zero_grad()
                losses.append(loss.item())
            after_epoch(epoch, sum(losses) / len(losses), time.monotonic() - started)

    def _answer_loss(self, batch: dict) -> Any:
        """모델의 답이 정답에서 얼마나 먼지(손실)를 답 자리에서만 구한다.

        모델이 아는 토큰이 15만 개쯤이라, 지시문 자리까지 토큰마다 점수를 내면 그 표 하나가 그래픽카드 메모리를 몇 GB 쓴다.
        그래서 모델의 속 계산까지만 하고, 점수는 답 자리에서만 낸다. 값은 모든 자리에서 낸 뒤 답 자리만 따질 때와 같다.
        """
        torch, _, _ = _libraries()
        whole = self._model.get_base_model()                    # 어댑터가 덧붙은, 글을 쓰는 모델
        body = getattr(whole, whole.base_model_prefix)          # 그 가운데 토큰 점수를 내기 전까지의 속 계산
        inner = body(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        # 한 자리의 속 계산은 그다음 토큰을 맞힌다. 그래서 정답 토큰의 한 칸 앞 자리에서 점수를 낸다
        expected = batch["labels"][:, 1:]
        is_answer = expected != IGNORED_LABEL
        scores = whole.get_output_embeddings()(inner[:, :-1][is_answer])
        return torch.nn.functional.cross_entropy(scores.float(), expected[is_answer])

    def _training_batch(self, examples: Sequence[TuningExample]) -> dict:
        """제목 몇 개를 길이를 맞춰 한 덩어리로 만든다. 답 부분만 맞고 틀림을 따지게 한다."""
        torch, _, _ = _libraries()
        rows = []
        for example in examples:
            asked = self._question_ids(example.title)
            answer = answer_for(example.uppers, self._tag_set) + self._tokenizer.eos_token   # 답이 끝났다는 표시까지 배운다
            answered = self._tokenizer(answer, add_special_tokens=False)["input_ids"]
            rows.append((asked + answered, [IGNORED_LABEL] * len(asked) + answered))
        longest = max(len(ids) for ids, _ in rows)
        pad = self._tokenizer.pad_token_id

        def padded(values: list[int], filler: int) -> list[int]:
            return values + [filler] * (longest - len(values))

        device = self._model.device
        return {"input_ids": torch.tensor([padded(ids, pad) for ids, _ in rows], device=device),
                "attention_mask": torch.tensor([padded([1] * len(ids), 0) for ids, _ in rows], device=device),
                "labels": torch.tensor([padded(labels, IGNORED_LABEL) for _, labels in rows], device=device)}

    def save_adapter(self, folder: Path) -> None:
        """지금의 어댑터를 그 폴더에 적는다. 모델 자체는 적지 않는다."""
        folder.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(folder))

    # ── 얼마나 썼는가 ─────────────────────────────────────────────────────────

    def peak_memory_megabytes(self) -> int:
        """이 프로그램이 지금까지 그래픽카드 메모리를 가장 많이 썼을 때의 양(MiB)."""
        torch, _, _ = _libraries()
        return round(torch.cuda.max_memory_allocated() / 2 ** 20)


def fetch_base_model(plan: TuningPlan, model_cache: Path) -> Path:
    """바탕이 되는 모델을 Hugging Face에서 받아 model_cache 에 둔다. 이미 받았으면 다시 받지 않는다. 받아 둔 폴더를 돌려준다."""
    try:
        import huggingface_hub
    except ImportError as error:
        raise TuningLibrariesMissing(
            f"학습에 쓰는 라이브러리가 없습니다 ({error.name}). 학습용 실행 환경(.venv-train)의 파이썬으로 실행합니다") from None
    return Path(huggingface_hub.snapshot_download(plan.base_model, revision=plan.revision, cache_dir=str(model_cache)))


def open_small_model(plan: TuningPlan, tag_set: TagSet, model_cache: Path,
                     adapter_folder: Path | None = None) -> SmallModel:
    """받아 둔 모델을 4비트로 줄여 그래픽카드에 올린다. adapter_folder를 주면 학습해 둔 어댑터를 덧붙인다."""
    torch, transformers, peft = _libraries()
    if not torch.cuda.is_available():
        raise TuningLibrariesMissing("그래픽카드를 쓸 수 없습니다. 그래픽카드용 torch가 깔려 있어야 합니다")
    if adapter_folder is not None and not adapter_folder.is_dir():
        raise SmallModelNotFetched(f"어댑터 폴더가 없습니다: {adapter_folder}")
    found = {"revision": plan.revision, "cache_dir": str(model_cache), "local_files_only": True}
    four_bit = transformers.BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(plan.base_model, **found)
        # use_kernels=False: transformers는 가만두면 계산을 빠르게 하는 조각을 인터넷에서 더 받아 온다. 받지 않게 끈다
        model = transformers.AutoModelForCausalLM.from_pretrained(
            plan.base_model, quantization_config=four_bit, device_map={"": 0}, use_kernels=False, **found)
    except OSError as error:
        raise SmallModelNotFetched(f"모델 {plan.base_model}을(를) 받아 둔 것이 없습니다 ({model_cache}). "
                                   f"먼저 받습니다: python -m kmec.pipelines.tune_tags fetch") from error
    if adapter_folder is not None:
        model = peft.PeftModel.from_pretrained(model, str(adapter_folder))
    return SmallModel(model, tokenizer, tag_set, plan)
