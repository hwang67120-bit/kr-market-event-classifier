"""테마 칸과 묶음 (docs/design.md 18번).

테마: 같은 주제로 묶은 종목 무리. 예: 태양광, 전기차.
칸: 제목 하나가 들어가는 자리. 테마마다 칸이 하나 있다.
묶음: 헷갈리기 쉬운 테마들의 칸을 한데 모은 것. 한 묶음 안의 테마들을 형제 테마라고 부른다.
묶음의 어느 칸에도 맞지 않는 제목은 "관계없음" 칸으로 간다.
"""
from dataclasses import dataclass

UNRELATED_BUCKET = "관계없음"   # 묶음의 어느 칸에도 맞지 않는 제목이 가는 칸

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
        if self.name == UNRELATED_BUCKET:
            raise InvalidThemes(f"{UNRELATED_BUCKET!r}은 칸 이름으로 쓸 수 없습니다 (따로 있는 칸입니다)")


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

    def bucket(self, name: str) -> ThemeBucket:
        for bucket in self.buckets:
            if bucket.name == name:
                return bucket
        raise InvalidThemes(f"묶음에 없는 칸입니다: {name!r} (있는 칸: {list(self.names)})")

    def siblings_of(self, name: str) -> tuple[ThemeBucket, ...]:
        """그 테마의 형제 테마들: 같은 묶음의 다른 칸."""
        self.bucket(name)   # 없는 칸이면 여기서 오류
        return tuple(bucket for bucket in self.buckets if bucket.name != name)
