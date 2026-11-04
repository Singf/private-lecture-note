"""
API 자동 점검. 서버가 떠 있는 상태에서 프로젝트 폴더에서 실행합니다.

    python tests/test_api.py samples/sample.wav

정상 3건과 실패 12건을 한 번에 돌려 통과 표를 찍습니다. 한 건이 터져도 나머지는 계속 잽니다.
"""
import io
import sys
import wave
from pathlib import Path

import numpy as np
import requests

BASE = "http://localhost:8000"
KEY = {"X-API-Key": "test-key-001"}


def wav_bytes(seconds, amplitude=0.0, sr=16000):
    """테스트용 wav. amplitude=0 이면 무음, 아니면 440Hz 소리."""
    t = np.arange(int(seconds * sr)) / sr
    samples = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def predict(files=None, data=None, headers=KEY):
    return requests.post(f"{BASE}/predict", files=files, data=data or {}, headers=headers, timeout=600)


def summarize(body, headers=KEY):
    return requests.post(f"{BASE}/summarize", json=body, headers=headers, timeout=600)


def main(sample_path):
    sample = Path(sample_path)
    tone = wav_bytes(3, amplitude=0.3)
    state = {"transcript": ""}

    def ok_predict():
        r = predict({"file": (sample.name, sample.read_bytes())})
        if r.status_code == 200:
            state["transcript"] = r.json()["text"]
        return r

    cases = [
        ("헬스체크", 200, lambda: requests.get(f"{BASE}/health", timeout=5)),
        ("정상 받아쓰기", 200, ok_predict),
        ("정상 복습 노트", 200, lambda: summarize({"transcript": state["transcript"] or "테스트 문장입니다."})),
        ("키 없음", 401, lambda: predict({"file": ("a.wav", tone)}, headers={})),
        ("잘못된 키", 401, lambda: predict({"file": ("a.wav", tone)}, headers={"X-API-Key": "wrong-key-999"})),
        ("파일 없음", 422, lambda: predict()),
        ("지원 안 하는 형식 (.txt)", 415, lambda: predict({"file": ("note.txt", b"hello")})),
        ("25MB 초과", 413, lambda: predict({"file": ("big.wav", b"\0" * (26 * 1024 * 1024))})),
        ("깨진 오디오", 422, lambda: predict({"file": ("broken.wav", b"not audio at all")})),
        ("무음", 422, lambda: predict({"file": ("silence.wav", wav_bytes(3))})),
        ("10분 초과", 422, lambda: predict({"file": ("long.wav", wav_bytes(601, 0.3))})),
        ("언어 값 오류", 422, lambda: predict({"file": ("a.wav", tone)}, data={"language": "klingon"})),
        ("용어 사전 300자 초과", 422, lambda: predict({"file": ("a.wav", tone)}, data={"glossary": "가" * 301})),
        ("빈 받아쓰기로 요약", 422, lambda: summarize({"transcript": "   "})),
        ("요약 키 없음", 401, lambda: summarize({"transcript": "테스트"}, headers={})),
    ]

    print("=" * 72)
    print(f"{'#':>2}  {'항목':<24} {'기대':>4} {'실제':>4}  판정   비고")
    print("-" * 72)
    passed = 0
    for i, (name, expected, fn) in enumerate(cases, start=1):
        try:
            r = fn()
            code = r.status_code
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            note = body.get("detail", "") if code != 200 else ""
            if isinstance(note, list):
                note = note[0].get("msg", "")
        except Exception as exc:
            code, note = "ERR", f"{type(exc).__name__}"
        ok = code == expected
        passed += ok
        print(f"{i:>2}  {name:<24} {expected:>4} {code:>4}  {'통과' if ok else '불통과'}  {str(note)[:30]}")
    print("-" * 72)
    print(f"  {len(cases)}개 중 {passed}개 통과")
    if state["transcript"]:
        print(f"\n  받아쓰기 앞부분 : {state['transcript'][:80]}...")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법 : python tests/test_api.py samples/sample.wav")
    main(sys.argv[1])
