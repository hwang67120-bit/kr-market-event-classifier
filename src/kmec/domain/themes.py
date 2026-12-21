"""테마 칸과 묶음 (docs/design.md 18번).

테마: 같은 주제로 묶은 종목 무리. 예: 태양광, 전기차.
칸: 제목 하나가 들어가는 자리. 테마마다 칸이 하나 있다.
묶음: 헷갈리기 쉬운 테마들의 칸을 한데 모은 것. 한 묶음 안의 테마들을 형제 테마라고 부른다.
묶음의 어느 칸에도 맞지 않는 제목은 "관계없음" 칸으로 간다.

테마 라벨: 문서 하나가 한 묶음에서 어느 칸으로 갔는지 적어 둔 것. 누가 붙였는지(라벨러)도 함께 적는다.
테마 확인: 테마 라벨이 테마 칸으로 보낸 문서가 그 테마의 기사가 맞는지, 다른 모델(확인하는 모델)이 한 번 더 답한 것.
"""
import hashlib
from dataclasses import dataclass

UNRELATED_BUCKET = "관계없음"   # 묶음의 어느 칸에도 맞지 않는 제목이 가는 칸
UNREAD_BUCKET = "parse_fail"   # 테마 라벨에서, 모델의 답을 읽지 못한 문서에 적는 칸

# 테마 확인의 결과
CONFIRMED = "confirmed"         # 확인하는 모델이 그 테마의 기사가 맞다고 답했다
REJECTED = "rejected"           # 아니라고 답했다
UNREAD_VERDICT = "parse_fail"   # 확인하는 모델의 답을 읽지 못했다
VERDICTS = (CONFIRMED, REJECTED, UNREAD_VERDICT)
VERDICT_NAMES = {CONFIRMED: "확인됨", REJECTED: "걸러짐", UNREAD_VERDICT: "답을 읽지 못함"}   # 실행 화면에 적는 이름

_MIN_BUCKETS = 2   # 칸이 하나뿐이면 견줄 형제 테마가 없다


class InvalidThemes(ValueError):
    """테마 칸이나 묶음이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class ThemeBucket:
    name: str
    description: str   # 테마 설명. 프롬프트에 한 줄로 들어간다

    def __post_init__(self) -> None:
        for field in ("name", "description"):
            text = getattr(self, field)
            if not isinstance(text, str) or not text or text != text.strip() or "\n" in text:
                raise InvalidThemes(f"칸의 {field}은 앞뒤 빈칸이 없는 한 줄짜리 글자여야 합니다: {text!r}")
        if self.name in (UNRELATED_BUCKET, UNREAD_BUCKET):
            raise InvalidThemes(f"{self.name!r}은 칸 이름으로 쓸 수 없습니다 (따로 쓰는 이름입니다)")


@dataclass(frozen=True, slots=True)
class ThemeGroup:
    """묶음: 형제 테마의 칸들. 적힌 순서를 지킨다."""
    buckets: tuple[ThemeBucket, ...]

    def __post_init__(self) -> None:
        if len(self.buckets) < _MIN_BUCKETS:
            raise InvalidThemes(f"묶음에는 칸이 {_MIN_BUCKETS}개 이상 있어야 합니다: {len(self.buckets)}개")
        if len(set(self.names)) != len(self.names):
            raise InvalidThemes(f"묶음에 이름이 같은 칸이 있습니다: {list(self.names)}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(bucket.name for bucket in self.buckets)

    @property
    def choices(self) -> tuple[str, ...]:
        """제목 하나가 갈 수 있는 모든 칸의 이름. 끝에 "관계없음"이 붙는다."""
        return (*self.names, UNRELATED_BUCKET)

    @property
    def fingerprint(self) -> str:
        """묶음의 지문. 칸의 이름, 설명, 순서 가운데 하나라도 바뀌면 달라진다."""
        lines = "\n".join(f"{bucket.name}\t{bucket.description}" for bucket in self.buckets)
        return hashlib.sha256(lines.encode("utf-8")).hexdigest()[:12]

    def bucket(self, name: str) -> ThemeBucket:
        for bucket in self.buckets:
            if bucket.name == name:
                return bucket
        raise InvalidThemes(f"묶음에 없는 칸입니다: {name!r} (있는 칸: {list(self.names)})")

    def siblings_of(self, name: str) -> tuple[ThemeBucket, ...]:
        """그 테마의 형제 테마들: 같은 묶음의 다른 칸."""
        self.bucket(name)   # 없는 칸이면 여기서 오류
        return tuple(bucket for bucket in self.buckets if bucket.name != name)


@dataclass(frozen=True, slots=True)
class ThemeLabel:
    """테마 라벨 한 건."""
    doc_id: str
    theme_group: str   # 묶음의 지문. 칸의 이름이나 설명이 바뀌면 다른 묶음이 된다
    labeler: str       # 누가 붙였나. 예: "llm:qwen2.5-latest:p1"(모델과 칸 고르기 프롬프트 판)
    bucket: str        # 칸 이름이나 "관계없음". 모델의 답을 읽지 못했으면 UNREAD_BUCKET

    def __post_init__(self) -> None:
        for field in ("doc_id", "theme_group", "labeler", "bucket"):
            text = getattr(self, field)
            if not isinstance(text, str) or not text.strip():
                raise InvalidThemes(f"테마 라벨의 {field}이 비어 있습니다")


@dataclass(frozen=True, slots=True)
class ThemeConfirmation:
    """테마 확인 한 건. 테마 라벨 하나(문서, 묶음, 라벨러)에 확인하는 모델 하나가 낸 결과다."""
    doc_id: str
    theme_group: str
    labeler: str       # 확인을 받는 테마 라벨의 라벨러 (칸을 고른 쪽)
    confirmer: str     # 확인한 쪽. 예: "llm:qwen2.5-latest:p1"(확인하는 모델과 예/아니오 프롬프트 판)
    verdict: str       # CONFIRMED, REJECTED, UNREAD_VERDICT 가운데 하나

    def __post_init__(self) -> None:
        for field in ("doc_id", "theme_group", "labeler", "confirmer"):
            text = getattr(self, field)
            if not isinstance(text, str) or not text.strip():
                raise InvalidThemes(f"테마 확인의 {field}이 비어 있습니다")
        if self.verdict not in VERDICTS:
            raise InvalidThemes(f"테마 확인의 결과는 {list(VERDICTS)} 가운데 하나여야 합니다: {self.verdict!r}")
