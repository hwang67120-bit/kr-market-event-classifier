"""태그 시험에서 함께 쓰는 것. 아래 태그와 낱말은 모두 시험용으로 지어낸 것이다."""
import json

from kmec.domain.tags import DetailTag, TagSet, UpperTag

TAGS_TEXT = '''
version = 1

[[uppers]]
name = "빛"
description = "빛으로 전기를 만드는 일"
words = ["빛"]

[[uppers.details]]
name = "지붕판"
description = "지붕에 얹는 판"
words = ["지붕판", "ROOF"]

[[uppers.details]]
name = "들판"
description = "들에 세우는 판"
words = ["들판"]

[[uppers]]
name = "바람"
description = "바람으로 전기를 만드는 일"
words = ["바람"]

[[uppers.details]]
name = "날개"
description = "바람을 받는 날개"
words = ["날개"]
'''

TAG_SET = TagSet(1, (
    UpperTag("빛", "빛으로 전기를 만드는 일", ("빛",), (
        DetailTag("지붕판", "지붕에 얹는 판", ("지붕판", "ROOF")),
        DetailTag("들판", "들에 세우는 판", ("들판",)))),
    UpperTag("바람", "바람으로 전기를 만드는 일", ("바람",), (
        DetailTag("날개", "바람을 받는 날개", ("날개",)),)),
))


def picked_one(name: str) -> str:
    """하나 고르기와 예/아니오에서 모델이 그 답을 고른 것처럼 꾸민 답."""
    return json.dumps({"answer": name}, ensure_ascii=False)


def picked_many(*names: str) -> str:
    """모두 고르기에서 모델이 그 태그들을 고른 것처럼 꾸민 답."""
    return json.dumps({"answers": list(names)}, ensure_ascii=False)


class ScriptedClient:
    """정해 둔 답을 차례로 돌려주는 가짜 LLM. 받은 물음을 적어 둔다."""
    model = "fake-model:1b"

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.asked: list[tuple[str, str, dict]] = []

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        self.asked.append((system, user, answer_shape))
        return self.answers.pop(0)

    def model_digest(self) -> str | None:
        return "sha256:fake-digest"


def tag_answers_text(fingerprint: str, answers: list) -> str:
    """태그 정답 파일의 글. answers 는 (문서, 꼭 붙어야 하는 태그 이름들, 붙어도 되는 태그 이름들)의 목록."""
    text = f'version = 1\ntag_set = "{fingerprint}"\n'
    for document, required, allowed in answers:
        text += (f'\n[[answers]]\ndoc = "{document.doc_id}"\nrequired = {json.dumps(required, ensure_ascii=False)}\n'
                 f'allowed = {json.dumps(allowed, ensure_ascii=False)}\nevents = ["other"]\n')
    return text
