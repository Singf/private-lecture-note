"""
GPU·모델 없이 서버의 인증·입력 검증·에러 처리만 확인합니다.
모델 함수를 가짜로 바꿔 끼우므로 몇 초 만에 끝납니다.

    python tests/test_offline.py

특히 "모델이 터졌을 때 500 을 내고, 응답에 Traceback 이나 파일 경로가 새지 않는가"를
실제 모델로는 일부러 만들기 어려워서 여기서 확인합니다.
"""
import io
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.model_service as ms  # noqa: E402

# ===== 모델을 가짜로 바꿔 끼웁니다 =====
ms.load_asr = lambda *a, **k: "fake-asr"
ms.load_llm = lambda *a, **k: "fake-llm"
ms.transcribe = lambda asr, audio, language, glossary: {
    "text": "가짜 받아쓰기", "segments": [{"start": 0.0, "end": 1.0, "text": "가짜 받아쓰기"}]}


def broken_summarize(*args):
    raise RuntimeError(r"C:\Users\secret\model.py 에서 가중치를 읽지 못했습니다")


ms.summarize = broken_summarize

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

KEY = {"X-API-Key": "test-key-001"}


def wav_bytes(seconds, amplitude=0.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    samples = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def main():
    tone = wav_bytes(3, amplitude=0.3)
    # raise_server_exceptions=False : 500 을 예외로 다시 던지지 말고 실제 응답으로 받습니다
    with TestClient(app, raise_server_exceptions=False) as c:
        def predict(files=None, data=None, headers=KEY):
            return c.post("/predict", files=files, data=data or {}, headers=headers)

        cases = [
            ("헬스체크", 200, lambda: c.get("/health")),
            ("정상 받아쓰기", 200, lambda: predict({"file": ("a.wav", tone)})),
            ("키 없음", 401, lambda: predict({"file": ("a.wav", tone)}, headers={})),
            ("잘못된 키", 401, lambda: predict({"file": ("a.wav", tone)}, headers={"X-API-Key": "wrong"})),
            ("파일 없음", 422, lambda: predict()),
            ("지원 안 하는 형식", 415, lambda: predict({"file": ("note.txt", b"hello")})),
            ("25MB 초과", 413, lambda: predict({"file": ("big.wav", b"\0" * (26 * 1024 * 1024))})),
            ("깨진 오디오", 422, lambda: predict({"file": ("broken.wav", b"not audio")})),
            ("무음", 422, lambda: predict({"file": ("silence.wav", wav_bytes(3))})),
            ("10분 초과", 422, lambda: predict({"file": ("long.wav", wav_bytes(601, 0.3))})),
            ("언어 값 오류", 422, lambda: predict({"file": ("a.wav", tone)}, data={"language": "klingon"})),
            ("용어 사전 300자 초과", 422, lambda: predict({"file": ("a.wav", tone)}, data={"glossary": "가" * 301})),
            ("빈 받아쓰기로 요약", 422, lambda: c.post("/summarize", json={"transcript": "   "}, headers=KEY)),
            ("모델 내부 오류", 500, lambda: c.post("/summarize", json={"transcript": "테스트"}, headers=KEY)),
        ]

        passed = 0
        for name, expected, fn in cases:
            r = fn()
            ok = r.status_code == expected
            if name == "모델 내부 오류":
                leaked = [w for w in ["Traceback", ".py", "RuntimeError", "secret"] if w in r.text]
                ok = ok and not leaked
                name += f" (새는 단어 {leaked})"
            passed += ok
            print(f"  {'통과' if ok else '불통과'}  {name:<28} 기대 {expected} / 실제 {r.status_code}")
        print(f"\n  {len(cases)}개 중 {passed}개 통과")


if __name__ == "__main__":
    main()
