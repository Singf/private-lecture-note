"""
입력/출력 스키마.

/predict 는 파일 업로드라 입력이 JSON 이 아니라 form 입니다.
그래서 입력 검증(language, glossary)은 main.py 의 Form(...) 에 걸고,
여기에는 응답 규격과 /summarize 의 JSON 입력을 둡니다.
"""
from pydantic import BaseModel, Field


class Segment(BaseModel):
    """타임스탬프가 붙은 받아쓰기 한 구간."""
    start: float = Field(description="구간 시작 (초)")
    end: float | None = Field(default=None, description="구간 끝 (초). 마지막 구간은 비어 있을 수 있습니다")
    text: str = Field(description="구간 텍스트")


class TranscribeResponse(BaseModel):
    """받아쓰기 응답."""
    success: bool = Field(default=True, description="요청 처리 성공 여부")
    text: str = Field(description="전체 받아쓰기")
    segments: list[Segment] = Field(default_factory=list, description="타임스탬프 구간 목록")
    duration_sec: float = Field(description="오디오 길이 (초)")
    elapsed_sec: float = Field(description="받아쓰기에 걸린 시간 (초)")
    model: str = Field(description="사용한 음성인식 모델")
    user: str = Field(description="인증된 사용자")


class SummarizeRequest(BaseModel):
    """복습 노트 생성 요청."""
    transcript: str = Field(
        ..., min_length=1, max_length=20000,
        description="받아쓰기 텍스트. 줄 앞에 [mm:ss] 가 있으면 목차에 씁니다",
    )
    max_new_tokens: int = Field(default=1024, ge=64, le=2048, description="생성할 최대 토큰 수")

    model_config = {
        "str_strip_whitespace": True,   # 공백만 있는 transcript 도 빈 값으로 보고 422
        "json_schema_extra": {
            "examples": [
                {
                    "transcript": "[00:00] 오늘은 FastAPI로 모델을 서빙하는 방법을 배웁니다.\n"
                                  "[00:12] Pydantic으로 입력을 검증하고 run_in_executor로 추론을 스레드에 넘깁니다.",
                    "max_new_tokens": 512,
                }
            ]
        },
    }


class SummarizeResponse(BaseModel):
    """복습 노트 응답."""
    success: bool = Field(default=True, description="요청 처리 성공 여부")
    summary: str = Field(description="마크다운 복습 노트")
    elapsed_sec: float = Field(description="생성에 걸린 시간 (초)")
    model: str = Field(description="사용한 언어 모델")
    user: str = Field(description="인증된 사용자")
