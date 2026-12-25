"""Ollama를 부르는 코드를, 이 컴퓨터 안에 띄운 가짜 Ollama로 본다."""
import pytest
from fake_llm_server import FIRST_QUESTION as FAKE_SERVER_FIRST_QUESTION
from fake_llm_server import FakeLlmServer, chat_reply, error_reply, unused_local_url

from kmec.label.ollama_client import (
    FIXED_SEED,
    FixedStartClient,
    LlmRequestRejected,
    LlmUnavailable,
    OllamaClient,
    OllamaEmbedder,
)

SHAPE = {"type": "object", "properties": {"category": {"type": "string", "enum": ["a", "b"]}},
         "required": ["category"]}


@pytest.fixture
def server():
    fake = FakeLlmServer().start()
    yield fake
    fake.stop()


def client_for(url: str, **changes) -> OllamaClient:
    values = dict(base_url=url, model="fake-model:1b", num_ctx=2048, max_output_tokens=40,
                  timeout_seconds=5, keep_alive_seconds=60)
    return OllamaClient(**{**values, **changes})


def test_answer_is_the_text_the_model_wrote(server):
    server.chat_replies.append(chat_reply('{"category": "a"}'))
    assert client_for(server.url).answer("지시문", "제목: 가", SHAPE) == '{"category": "a"}'


def test_the_request_fixes_everything_that_could_change_the_answer(server):
    server.chat_replies.append(chat_reply("{}"))
    client_for(server.url, num_ctx=1024, max_output_tokens=16, keep_alive_seconds=0).answer(
        "지시문", "제목: 유상증자 결정", SHAPE)
    method, path, body = server.received[0]
    assert (method, path) == ("POST", "/api/chat")
    assert body == {
        "model": "fake-model:1b",
        "messages": [{"role": "system", "content": "지시문"},
                     {"role": "user", "content": "제목: 유상증자 결정"}],
        "stream": False,
        "format": SHAPE,
        "think": False,
        "options": {"temperature": 0, "seed": FIXED_SEED, "num_ctx": 1024, "num_predict": 16},
        "keep_alive": 0,
    }


def test_korean_text_arrives_unbroken(server):
    server.chat_replies.append(chat_reply('{"category": "가나다"}'))
    assert client_for(server.url).answer("가", "나", SHAPE) == '{"category": "가나다"}'
    assert server.chat_bodies[0]["messages"][1]["content"] == "나"


def test_model_digest_is_read_from_the_model_list(server):
    assert client_for(server.url).model_digest() == "sha256:fake-digest"
    assert server.received[0][:2] == ("GET", "/api/tags")


def test_model_digest_is_none_when_the_server_does_not_have_the_model(server):
    assert client_for(server.url, model="other-model:7b").model_digest() is None


def test_a_server_error_is_worth_asking_again(server):
    server.chat_replies.append(error_reply(503, "모델을 올리는 중"))
    with pytest.raises(LlmUnavailable, match="응답 코드 503: 모델을 올리는 중"):
        client_for(server.url).answer("가", "나", SHAPE)


def test_a_rejected_request_is_not_worth_asking_again(server):
    server.chat_replies.append(error_reply(404, "model 'x' not found"))
    with pytest.raises(LlmRequestRejected, match="응답 코드 404: model 'x' not found"):
        client_for(server.url).answer("가", "나", SHAPE)


def test_a_slow_server_times_out(server):
    server.delay_seconds = 1.0
    server.chat_replies.append(chat_reply("{}"))
    with pytest.raises(LlmUnavailable, match="닿지 못했습니다"):
        client_for(server.url, timeout_seconds=0.2).answer("가", "나", SHAPE)


def test_a_server_that_is_off_is_unavailable():
    with pytest.raises(LlmUnavailable, match="닿지 못했습니다"):
        client_for(unused_local_url()).answer("가", "나", SHAPE)


@pytest.mark.parametrize("payload", [b"<html>", b"[1, 2]", b'{"message": {}}', b'{"message": "x"}',
                                      b'{"message": {"content": 3}}'])
def test_a_reply_without_text_is_unavailable(server, payload):
    server.chat_replies.append((200, payload))
    with pytest.raises(LlmUnavailable):
        client_for(server.url).answer("가", "나", SHAPE)


def test_an_empty_answer_is_still_an_answer(server):
    """빈 답은 Ollama 탈이 아니다. 읽지 못한 답으로 남길 수 있게 그대로 돌려준다."""
    server.chat_replies.append(chat_reply(""))
    assert client_for(server.url).answer("가", "나", SHAPE) == ""


# ── 실행마다 같은 상태에서 시작하기 ───────────────────────────────────────────

FIRST = "늘 먼저 보내는 물음"


class ScriptedSend:
    """Ollama 대신 불리는 가짜. 받은 것을 차례로 적어 두고, 물음마다 그 물음의 글을 답으로 돌려준다."""

    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on             # 이 글을 물으면 Ollama가 탈난 것처럼 군다 (한 번만)
        self.steps: list[tuple[str, ...]] = []

    def __call__(self, url: str, body: dict | None, timeout: float) -> dict:
        if url.endswith("/api/generate"):
            self.steps.append(("내리기", body["model"], str(body["keep_alive"])))
            return {"done": True, "done_reason": "unload"}
        system, user = (message["content"] for message in body["messages"])
        self.steps.append(("물음", system, user))
        if user == self.fail_on:
            self.fail_on = None
            raise LlmUnavailable("시험: Ollama가 탈났다")
        return {"message": {"content": f"{user}의 답"}}


def fixed_start(send: ScriptedSend) -> FixedStartClient:
    return FixedStartClient(client_for("http://127.0.0.1:1", send=send), FIRST)


def test_unload_asks_the_server_to_drop_the_model(server):
    client_for(server.url).unload()
    assert server.received == [("POST", "/api/generate", {"model": "fake-model:1b", "keep_alive": 0})]


def test_the_first_answer_unloads_the_model_and_asks_the_fixed_question_first():
    send = ScriptedSend()
    assert fixed_start(send).answer("지시문", "제목: 가", SHAPE) == "제목: 가의 답"
    assert send.steps == [("내리기", "fake-model:1b", "0"), ("물음", "지시문", FIRST), ("물음", "지시문", "제목: 가")]


def test_later_answers_with_the_same_instructions_go_straight_to_the_question():
    send = ScriptedSend()
    client = fixed_start(send)
    client.answer("지시문", "제목: 가", SHAPE)
    assert client.answer("지시문", "제목: 나", SHAPE) == "제목: 나의 답"
    assert send.steps[3:] == [("물음", "지시문", "제목: 나")]


def test_other_instructions_get_the_fixed_question_once_without_unloading_again():
    send = ScriptedSend()
    client = fixed_start(send)
    client.answer("지시문", "제목: 가", SHAPE)
    client.answer("다른 지시문", "제목: 가", SHAPE)
    client.answer("다른 지시문", "제목: 나", SHAPE)
    assert send.steps[3:] == [("물음", "다른 지시문", FIRST), ("물음", "다른 지시문", "제목: 가"),
                              ("물음", "다른 지시문", "제목: 나")]


def test_the_fixed_question_uses_the_same_request_as_a_real_question(server):
    server.chat_replies.append(chat_reply("{}"))
    FixedStartClient(client_for(server.url), FAKE_SERVER_FIRST_QUESTION).answer("지시문", "제목: 가", SHAPE)
    first, real = server.first_question_bodies[0], server.chat_bodies[0]
    assert first["messages"][1]["content"] == FAKE_SERVER_FIRST_QUESTION
    assert {**first, "messages": real["messages"]} == real      # 물음의 글만 다르고 나머지는 같다


def test_a_start_that_failed_is_done_again_from_unloading():
    """맨 처음 물음에서 Ollama가 탈나면, 다음에 물을 때 내리기부터 다시 한다. 어중간한 상태에서 묻지 않는다."""
    send = ScriptedSend(fail_on=FIRST)
    client = fixed_start(send)
    with pytest.raises(LlmUnavailable):
        client.answer("지시문", "제목: 가", SHAPE)
    assert client.answer("지시문", "제목: 가", SHAPE) == "제목: 가의 답"
    start = [("내리기", "fake-model:1b", "0"), ("물음", "지시문", FIRST)]
    assert send.steps == start + start + [("물음", "지시문", "제목: 가")]


def test_the_model_name_and_digest_are_those_of_the_server_client(server):
    client = FixedStartClient(client_for(server.url), FIRST)
    assert (client.model, client.model_digest()) == ("fake-model:1b", "sha256:fake-digest")
    assert server.steps == ["모델 목록"]                      # 이름과 지문을 읽는 것만으로는 모델을 내리지 않는다


# ── 글을 벡터로 바꾸기 ────────────────────────────────────────────────────────

class RecordingSend:
    """Ollama 대신 불리는 가짜. 받은 것을 적어 두고, 정해 둔 답을 돌려준다."""

    def __init__(self, reply: dict):
        self.reply = reply
        self.calls: list[tuple[str, dict | None, float]] = []

    def __call__(self, url: str, body: dict | None, timeout: float) -> dict:
        self.calls.append((url, body, timeout))
        return self.reply


def embedder_with(send: RecordingSend) -> OllamaEmbedder:
    return OllamaEmbedder("http://127.0.0.1:1", "fake-embedder", timeout_seconds=5,
                          keep_alive_seconds=60, send=send)


def test_vectors_come_back_one_per_text_in_the_given_order():
    send = RecordingSend({"embeddings": [[1.0, 0.0], [0.5, 2]]})
    assert embedder_with(send).vectors(("첫 글", "둘째 글")) == [[1.0, 0.0], [0.5, 2]]
    assert send.calls == [("http://127.0.0.1:1/api/embed",
                           {"model": "fake-embedder", "input": ["첫 글", "둘째 글"], "keep_alive": 60}, 5)]


@pytest.mark.parametrize("reply", [
    {},                                       # 벡터가 없음
    {"embeddings": "x"},
    {"embeddings": [[1.0, 0.0]]},             # 글은 둘인데 벡터는 하나
    {"embeddings": [[1.0, 0.0], []]},         # 빈 벡터
    {"embeddings": [[1.0, 0.0], [1.0, "a"]]},
    {"embeddings": [[1.0, 0.0], [True, 0.0]]},
    {"embeddings": [[1.0, 0.0], None]},
])
def test_a_reply_without_a_vector_for_every_text_is_unavailable(reply):
    with pytest.raises(LlmUnavailable, match="벡터 2개"):
        embedder_with(RecordingSend(reply)).vectors(["첫 글", "둘째 글"])


def test_the_embedder_reaches_the_server_the_same_way_as_the_chat_client():
    with pytest.raises(LlmUnavailable, match="닿지 못했습니다"):
        OllamaEmbedder(unused_local_url(), "fake-embedder", timeout_seconds=5,
                       keep_alive_seconds=0).vectors(["글"])
