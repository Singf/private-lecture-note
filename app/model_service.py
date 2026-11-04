"""
모델 로드와 추론 함수.

서버(app/main.py)와 평가 스크립트(eval/run_eval.py)가 같은 함수를 씁니다.
그래야 평가에서 잰 숫자가 서비스의 숫자와 같습니다.
"""
import os
import re
import subprocess
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

ASR_MODEL_ID = "openai/whisper-large-v3-turbo"
LLM_MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"   # 6개 비교 후 선택 (eval/llm_compare.md)
SAMPLE_RATE = 16000   # Whisper 가 학습한 샘플레이트

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

SYSTEM_PROMPT = (
    "너는 IT 강의 복습 노트를 만드는 조교다. 답변은 반드시 한국어로 쓴다. "
    "받아쓰기에 있는 내용만 근거로 쓰고, 받아쓰기에 없는 내용은 지어내지 않는다."
)

NOTE_TEMPLATE = """다음은 강의 받아쓰기다. 줄 앞의 [mm:ss]는 그 말이 나온 시각이다.
아래 형식의 마크다운으로 복습 노트를 만들어라.

## 3줄 요약
## 핵심 개념
## 용어 풀이
## 복습 질문
(3개)

[받아쓰기]
{transcript}"""


class AudioDecodeError(Exception):
    """ffmpeg 가 읽지 못한 오디오."""


def load_asr(model_id: str = ASR_MODEL_ID):
    """Whisper 받아쓰기 파이프라인을 올립니다."""
    return pipeline("automatic-speech-recognition", model=model_id, dtype=DTYPE, device=DEVICE)


def _allow_explicit_head_dim():
    """transformers 5.22 우회 : Llama 설정 검사가 hidden_size 를 head 수로 나눠떨어지게 요구합니다.

    Kanana-1.5 는 head_dim 을 따로 정해 두어(hidden 1792, head 24) 원래 나눠떨어지지 않아도 정상 동작하는데
    이 검사에 막혀 로드가 실패합니다. 그 검사 하나만 뺍니다. 라이브러리가 고쳐지면 지워도 됩니다.
    """
    from transformers import LlamaConfig
    LlamaConfig.__class_validators__ = [v for v in LlamaConfig.__class_validators__
                                        if v.__name__ != "validate_architecture"]


def load_llm(model_id: str = LLM_MODEL_ID, trust_remote_code: bool = False):
    """요약용 언어 모델을 올립니다. Qwen 은 GPT-2 구조가 아니라 Auto 클래스로 불러야 합니다.

    trust_remote_code 는 모델 저장소의 코드를 실행해야 하는 모델(예: Kanana-2)에만 켭니다.
    """
    _allow_explicit_head_dim()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=DTYPE, trust_remote_code=trust_remote_code).to(DEVICE)
    model.eval()
    return tokenizer, model


def decode_audio(data: bytes, suffix: str = "") -> np.ndarray:
    """어떤 형식이든 ffmpeg 로 16kHz 모노 float32 배열로 바꿉니다.

    m4a 는 파일 끝에 목차(moov)가 있는 경우가 많아 파이프로는 못 읽으므로
    임시 파일로 저장한 뒤 읽습니다.
    """
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
    finally:
        os.remove(path)
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError(proc.stderr.decode(errors="ignore")[-300:])
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _strip_prompt(text: str, prompt: str) -> str:
    """파이프라인이 출력 앞에 용어 사전(prompt)을 붙여 내보내는 경우 잘라냅니다."""
    text = text.strip()
    if prompt and text.startswith(prompt):
        text = text[len(prompt):].strip()
    return text


def transcribe(asr, audio: np.ndarray, language: str = "korean", glossary: str = "") -> dict:
    """오디오 배열을 받아 전체 텍스트와 타임스탬프 구간을 돌려줍니다.

    chunk_length_s 를 주지 않으면 30초가 넘는 오디오는 Whisper 자체의
    긴 오디오 방식(앞 구간을 이어 받는 순차 디코딩)으로 처리됩니다.
    glossary 는 Whisper 의 prompt_ids 로 넘겨 그 단어 쪽으로 인식을 유도합니다.
    """
    prompt = glossary.strip()
    generate_kwargs = {"language": language, "task": "transcribe"}
    if prompt:
        generate_kwargs["prompt_ids"] = asr.tokenizer.get_prompt_ids(prompt, return_tensors="pt").to(asr.device)

    out = asr(
        {"raw": audio, "sampling_rate": SAMPLE_RATE},
        return_timestamps=True,
        generate_kwargs=generate_kwargs,
    )

    segments = []
    for chunk in out.get("chunks", []):
        text = _strip_prompt(chunk["text"], prompt)
        if text:
            start, end = chunk["timestamp"]
            segments.append({"start": float(start or 0.0), "end": None if end is None else float(end), "text": text})

    text = " ".join(s["text"] for s in segments) if segments else _strip_prompt(out["text"], prompt)
    return {"text": text, "segments": segments}


def _generate(llm, user_prompt: str, max_new_tokens: int) -> str:
    """시스템 프롬프트와 함께 한 번 생성합니다."""
    tokenizer, model = llm
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    # enable_thinking=False : Qwen3 의 생각 모드를 끕니다. 이 옵션을 쓰지 않는 모델의 템플릿은 무시합니다
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ===== 목차 : 시각은 코드가, 주제만 모델이 =====
# 작은 모델에게 목차를 통째로 맡기면 시각을 지어내거나 형식 예시(mm:ss)를 그대로 따라 씁니다.
# 그래서 받아쓰기를 짧은 구간으로 "작게 자르고", 모델은 주제가 바뀌는 구간 번호와 주제만 고르게 해서 "주제로 묶습니다".
# 시각은 코드가 그 구간의 실제 시작 시각을 붙이므로 항상 맞습니다.

TIME_LINE = re.compile(r"^\s*\[(\d{1,3}):(\d{2})\]\s*(.*)$")
TOC_LINE = re.compile(r"^\s*[-*]?\s*(?:구간\s*)?\[?(\d+)\]?\s*[:.)\]-]\s*(.+)$")
CHUNK_SEC = 20        # 작게 자르는 단위 (초)
MAX_CHUNKS = 30       # 긴 강의는 단위를 늘려 구간 수를 이 안으로 맞춥니다

TOC_TEMPLATE = """다음은 강의 받아쓰기를 번호를 붙인 짧은 구간으로 나눈 것이다.
강의 주제가 바뀌는 곳마다 목차 항목을 하나씩 만들어라.

규칙
- 한 줄에 항목 하나. 줄은 구간 번호(숫자), 콜론, 주제 순서로만 쓴다
- 같은 주제가 이어지는 구간들은 하나로 묶고, 그 주제가 시작되는 구간의 번호만 쓴다
- 주제는 그 구간들에 실제로 나온 내용을 20자 안팎으로 쓴다
- 항목은 {max_items}개 이하로 만들고 다른 말은 쓰지 않는다

[구간]
{chunks}"""


def _mmss(sec: float) -> str:
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


def _timed_lines(transcript: str) -> list[tuple[int, str]]:
    """'[mm:ss] 문장' 줄을 (초, 문장) 목록으로 읽습니다. 화면에서 고친 받아쓰기도 같은 형식입니다."""
    lines = []
    for raw in transcript.splitlines():
        m = TIME_LINE.match(raw)
        if m and m.group(3).strip():
            lines.append((int(m.group(1)) * 60 + int(m.group(2)), m.group(3).strip()))
    return lines


def _chunks(lines: list[tuple[int, str]]) -> list[list]:
    """받아쓰기 줄을 20초 안팎의 구간으로 묶습니다 (긴 강의는 구간이 MAX_CHUNKS 를 넘지 않게 단위를 늘림)."""
    unit = max(CHUNK_SEC, (lines[-1][0] - lines[0][0]) / MAX_CHUNKS)
    chunks = []
    for sec, text in lines:
        if not chunks or sec - chunks[-1][0] >= unit:
            chunks.append([sec, text])
        else:
            chunks[-1][1] += " " + text
    return chunks


def _parse_toc(text: str, n_chunks: int) -> list[tuple[int, str]]:
    """'번호: 주제' 줄만 받습니다. 범위 밖이거나 번호가 거꾸로 가거나 형식 낱말을 그대로 쓴 줄은 버립니다."""
    items, last = [], 0
    for raw in text.splitlines():
        m = TOC_LINE.match(raw.replace("*", "").replace("`", ""))   # **1**: 처럼 굵게 쓴 번호도 받음
        if not m:
            continue
        idx, topic = int(m.group(1)), m.group(2).strip(" *`\"'")
        if last < idx <= n_chunks and topic and topic not in {"주제", "구간 번호", "구간번호"}:
            items.append((idx, topic))
            last = idx
    return items


def build_toc(llm, transcript: str) -> str:
    """시각이 맞는 목차를 만듭니다. 받아쓰기에 [mm:ss] 줄이 없으면 빈 문자열."""
    lines = _timed_lines(transcript)
    if not lines:
        return ""
    chunks = _chunks(lines)
    numbered = "\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(chunks, start=1))
    raw = _generate(llm, TOC_TEMPLATE.format(chunks=numbered, max_items=min(8, len(chunks))), max_new_tokens=256)
    items = _parse_toc(raw, len(chunks))
    if not items:     # 모델이 형식을 못 지키면 구간 첫머리를 그대로 씁니다 (시각은 여전히 정확)
        items = [(i, text[:25] + "…") for i, (_, text) in enumerate(chunks, start=1)]
    return "\n".join(f"- {_mmss(chunks[i - 1][0])} {topic}" for i, topic in items)


def summarize(llm, transcript: str, max_new_tokens: int = 1024) -> str:
    """받아쓰기를 강의 복습 노트(마크다운)로 정리합니다. 목차는 build_toc 가 따로 만들어 붙입니다."""
    note = _generate(llm, NOTE_TEMPLATE.format(transcript=transcript), max_new_tokens)
    toc = build_toc(llm, transcript)
    return f"{note}\n\n## 목차\n\n{toc}" if toc else note
