"""
받아쓰기 정확도 평가 : CER 두 가지, 용어 적중률, 처리 시간.

    python eval/run_eval.py samples/sample.wav eval/reference.txt

reference.txt 는 같은 클립의 정답 받아쓰기입니다. 기본 모델 결과를 손으로 고쳐 만들면 빠릅니다.
모델마다 용어 사전 유무 두 조합을 같은 클립으로 돌려 eval/results.md 에 표로 남깁니다.
서버와 같은 함수(app/model_service.py)를 쓰므로 여기서 잰 숫자가 서비스의 숫자입니다.

- 원문 CER     : 표기 차이(트랜스포머 vs Transformer)도 오류로 셉니다. 노트 품질 관점
- 표기 통일 CER : data/aliases.txt 로 같은 소리의 다른 표기를 양쪽 모두 하나로 맞춘 뒤 셉니다. 순수 인식 관점
두 값의 차이가 표기 문제의 크기입니다.
"""
import re
import sys
import time
from pathlib import Path

import jiwer
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.model_service as ms  # noqa: E402

MODELS = [
    ms.ASR_MODEL_ID,                         # 기본 turbo
    "imTak/whisper_large_v3_turbo_Korean2",  # 한국어(Zeroth-Korean)로 추가 학습한 turbo, MIT
    "openai/whisper-large-v3",               # turbo 의 원본 (디코더 32층)
    "openai/whisper-medium",
    "openai/whisper-small",
]
GLOSSARY = (ROOT / "data" / "glossary.txt").read_text(encoding="utf-8").strip()
TERMS = [t.strip() for t in GLOSSARY.split(",") if t.strip()]


def normalize(text):
    """띄어쓰기·문장부호·밑줄 차이는 오류로 세지 않도록 지우고, 영문은 소문자로 맞춥니다."""
    return re.sub(r"[\W_]", "", text).lower()


def load_aliases(path):
    """'대표 = 표기1, 표기2' 줄을 (정규화한 다른 표기, 정규화한 대표 표기) 목록으로 읽습니다.

    긴 표기부터 바꿔야 '챗지피티'가 '지피티'보다 먼저 처리됩니다.
    """
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        canon, variants = line.split("=", 1)
        pairs += [(normalize(v), normalize(canon)) for v in variants.split(",") if normalize(v)]
    return sorted(pairs, key=lambda p: -len(p[0]))


ALIASES = load_aliases(ROOT / "data" / "aliases.txt")


def unify(text):
    """정규화한 뒤 대응표로 표기를 통일합니다."""
    t = normalize(text)
    for variant, canon in ALIASES:
        t = t.replace(variant, canon)
    return t


def term_hits(hyp, ref):
    """정답에 나오는 용어 중 받아쓰기에도 그대로 나온 횟수."""
    h, r = normalize(hyp), normalize(ref)
    hit = total = 0
    for term in map(normalize, TERMS):
        n = r.count(term)
        if n:
            total += n
            hit += min(n, h.count(term))
    return hit, total


def main(audio_path, ref_path):
    audio_path, ref_path = Path(audio_path), Path(ref_path)
    audio = ms.decode_audio(audio_path.read_bytes(), audio_path.suffix)
    ref = ref_path.read_text(encoding="utf-8")
    print(f"클립 {len(audio) / ms.SAMPLE_RATE:.1f}초, 정답 {len(normalize(ref))}자, 용어 {len(TERMS)}개")

    rows = []
    for model_id in MODELS:
        try:
            asr = ms.load_asr(model_id)
        except Exception as exc:
            print(f"  {model_id} 로드 실패 ({type(exc).__name__}: {exc}) — 건너뜁니다")
            continue
        ms.transcribe(asr, audio[: ms.SAMPLE_RATE * 5])   # 첫 호출의 준비 시간이 측정에 섞이지 않게 한 번 돌려 둡니다

        for use_glossary in (False, True):
            t0 = time.perf_counter()
            hyp = ms.transcribe(asr, audio, "korean", GLOSSARY if use_glossary else "")["text"]
            elapsed = time.perf_counter() - t0
            cer = jiwer.cer(normalize(ref), normalize(hyp))
            cer_unified = jiwer.cer(unify(ref), unify(hyp))
            hit, total = term_hits(hyp, ref)
            tag = f"{model_id.split('/')[-1]}_{'glossary' if use_glossary else 'plain'}"
            (ROOT / "eval" / f"hyp_{tag}.txt").write_text(hyp, encoding="utf-8")
            rows.append((model_id, "있음" if use_glossary else "없음", cer, cer_unified, hit, total, elapsed))
            print(f"  {tag:<45} 원문 CER {cer:.2%}  표기 통일 CER {cer_unified:.2%}  용어 {hit}/{total}  {elapsed:.1f}초")

        del asr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lines = [
        f"# 받아쓰기 평가 결과\n",
        f"- 클립 길이 : {len(audio) / ms.SAMPLE_RATE:.1f}초",
        f"- 정규화 : 띄어쓰기·문장부호·밑줄 제거, 영문 소문자",
        f"- 원문 CER : 표기 차이도 오류로 셈 / 표기 통일 CER : `data/aliases.txt`로 같은 소리의 다른 표기를 맞춘 뒤 셈",
        f"- 용어 사전 : {GLOSSARY}\n",
        "| 모델 | 용어 사전 | 원문 CER | 표기 통일 CER | 용어 적중 | 처리 시간 |",
        "|---|---|---|---|---|---|",
    ]
    for model_id, g, cer, cer_unified, hit, total, elapsed in rows:
        rate = f"{hit}/{total} ({hit / total:.0%})" if total else "정답에 용어 없음"
        lines.append(f"| `{model_id}` | {g} | {cer:.2%} | {cer_unified:.2%} | {rate} | {elapsed:.1f}초 |")
    out = ROOT / "eval" / "results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n표 저장 : {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("사용법 : python eval/run_eval.py samples/sample.wav eval/reference.txt")
    main(sys.argv[1], sys.argv[2])
