"""
프라이빗 강의 받아쓰기·복습 노트 서버.

POST /predict    : 강의 녹음 → 받아쓰기 (Whisper)
POST /summarize  : 받아쓰기 → 복습 노트 (Kanana-1.5)
GET  /health     : 두 모델이 올라왔는지
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile

import app.model_service as ms
from app.auth import verify_api_key
from app.error_handlers import register_error_handlers
from app.logger_config import setup_logger
from app.middleware import RequestLoggingMiddleware
from app.schemas import SummarizeRequest, SummarizeResponse, TranscribeResponse

logger = setup_logger("ml_api")

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"}
MAX_BYTES = 25 * 1024 * 1024     # 25MB. 16kHz 모노 wav 기준 약 13분
MAX_SECONDS = 600                # 10분. 1단계 실측으로 정한 상한
SILENCE_RMS = 1e-3               # 이보다 작으면 무음으로 봅니다 (Whisper 는 무음에서 말을 지어냅니다)

MODELS = {"asr": None, "llm": None}

# GPU 가 한 장이라 추론은 한 번에 하나씩만 돌립니다. 나머지 요청은 여기서 줄을 섭니다
gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"모델 로드 중 : {ms.ASR_MODEL_ID}, {ms.LLM_MODEL_ID}")
    MODELS["asr"] = ms.load_asr()
    MODELS["llm"] = ms.load_llm()
    logger.info("모델 로드 완료")
    yield
    MODELS["asr"] = MODELS["llm"] = None


app = FastAPI(
    title="프라이빗 강의 노트",
    description="강의 녹음을 내 서버 안에서 받아쓰고 복습 노트로 정리합니다. 데이터는 외부로 나가지 않습니다.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestLoggingMiddleware)
register_error_handlers(app)


async def run_on_gpu(fn, *args):
    """무거운 동기 추론을 GPU 전용 스레드에서 돌려 이벤트 루프가 멈추지 않게 합니다."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(gpu_executor, fn, *args)


@app.get("/health", tags=["System"])
async def health():
    ready = MODELS["asr"] is not None and MODELS["llm"] is not None
    return {"status": "healthy" if ready else "loading", "asr": ms.ASR_MODEL_ID, "llm": ms.LLM_MODEL_ID}


@app.post("/predict", response_model=TranscribeResponse, tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="강의 녹음 (wav, mp3, m4a, webm, ogg, flac / 25MB, 10분 이하)"),
    language: Literal["korean", "english"] = Form("korean", description="강의 언어"),
    glossary: str = Form("", max_length=300, description="잘 틀리는 용어를 쉼표로 구분해 적습니다"),
    user: str = Depends(verify_api_key),
):
    """강의 녹음을 받아 타임스탬프가 붙은 받아쓰기를 돌려줍니다."""
    if MODELS["asr"] is None:
        raise HTTPException(status_code=503, detail="모델이 아직 로드되지 않았습니다.")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=415, detail=f"지원하지 않는 형식입니다. 가능한 형식 : {sorted(ALLOWED_EXT)}")

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"파일이 너무 큽니다. {MAX_BYTES // (1024 * 1024)}MB 이하로 올려 주세요.")

    loop = asyncio.get_running_loop()
    try:
        audio = await loop.run_in_executor(None, ms.decode_audio, data, ext)
    except ms.AudioDecodeError:
        raise HTTPException(status_code=422, detail="오디오를 읽을 수 없습니다. 파일이 손상되었거나 형식이 맞지 않습니다.")

    duration = len(audio) / ms.SAMPLE_RATE
    if duration > MAX_SECONDS:
        raise HTTPException(status_code=422, detail=f"오디오가 너무 깁니다 ({duration:.0f}초). {MAX_SECONDS // 60}분 이하로 잘라 주세요.")
    if float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS:
        raise HTTPException(status_code=422, detail="소리가 거의 없는 오디오입니다. 녹음이 제대로 되었는지 확인해 주세요.")

    logger.info(f"받아쓰기 요청 — 사용자: {user}, 길이: {duration:.1f}초, 용어 사전: {bool(glossary.strip())}")
    t0 = time.perf_counter()
    result = await run_on_gpu(ms.transcribe, MODELS["asr"], audio, language, glossary)

    return TranscribeResponse(
        text=result["text"],
        segments=result["segments"],
        duration_sec=round(duration, 2),
        elapsed_sec=round(time.perf_counter() - t0, 2),
        model=ms.ASR_MODEL_ID,
        user=user,
    )


@app.post("/summarize", response_model=SummarizeResponse, tags=["Inference"])
async def summarize(req: SummarizeRequest, user: str = Depends(verify_api_key)):
    """받아쓰기를 강의 복습 노트(마크다운)로 정리합니다."""
    if MODELS["llm"] is None:
        raise HTTPException(status_code=503, detail="모델이 아직 로드되지 않았습니다.")

    logger.info(f"복습 노트 요청 — 사용자: {user}, 길이: {len(req.transcript)}자")
    t0 = time.perf_counter()
    summary = await run_on_gpu(ms.summarize, MODELS["llm"], req.transcript, req.max_new_tokens)

    return SummarizeResponse(
        summary=summary,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        model=ms.LLM_MODEL_ID,
        user=user,
    )
