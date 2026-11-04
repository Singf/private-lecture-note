"""
프라이빗 강의 노트 화면.

실행 : 프로젝트 폴더에서  streamlit run frontend/app.py
       (FastAPI 서버가 먼저 떠 있어야 합니다)
"""
from pathlib import Path

import requests
import streamlit as st

API_BASE = "http://localhost:8000"
GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "data" / "glossary.txt"
ALLOWED_TYPES = ["wav", "mp3", "m4a", "webm", "ogg", "flac"]

st.set_page_config(page_title="프라이빗 강의 노트", page_icon="🎙", layout="wide")


def call_api(method, path, api_key=None, timeout=10, **kwargs):
    """API 를 부르고 (결과, 에러 메시지) 를 돌려줍니다."""
    headers = {"X-API-Key": api_key} if api_key else {}
    try:
        resp = requests.request(method, f"{API_BASE}{path}", headers=headers, timeout=timeout, **kwargs)
    except requests.exceptions.ConnectionError:
        return None, "서버에 연결할 수 없습니다. FastAPI 서버를 먼저 실행하세요."
    except requests.exceptions.Timeout:
        return None, "서버 응답이 너무 늦습니다."
    if resp.status_code == 200:
        return resp.json(), None
    try:
        body = resp.json()
        detail = body.get("detail") or body.get("error")
    except ValueError:
        detail = resp.text
    if isinstance(detail, list):          # Pydantic 검증 오류(422)는 목록으로 옵니다
        detail = detail[0].get("msg", "입력값 오류")
    return None, f"HTTP {resp.status_code} — {detail}"


def mmss(sec):
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


# ===== 사이드바 =====
with st.sidebar:
    st.header("⚙️ 설정")
    api_key = st.text_input("API Key", value="test-key-001", type="password")
    language = st.selectbox("강의 언어", ["korean", "english"],
                            format_func=lambda x: {"korean": "한국어", "english": "영어"}[x])
    default_glossary = GLOSSARY_PATH.read_text(encoding="utf-8").strip() if GLOSSARY_PATH.exists() else ""
    glossary = st.text_area("용어 사전 (쉼표로 구분)", value=default_glossary, height=130,
                            help="받아쓰기가 자주 틀리는 용어를 적으면 그 단어 쪽으로 인식을 유도합니다")
    st.caption(f"{len(glossary)}/300자")

    st.divider()
    health, _ = call_api("get", "/health", timeout=3)
    if health and health.get("status") == "healthy":
        st.success("🟢 서버 연결됨")
        st.caption(f"받아쓰기 : {health['asr']}")
        st.caption(f"요약 : {health['llm']}")
    elif health:
        st.warning("🟡 모델 로딩 중...")
    else:
        st.error("🔴 서버 연결 실패")

# ===== 본문 =====
st.title("🎙 프라이빗 강의 노트")
st.write("강의 녹음을 **내 서버 안에서** 받아쓰고 복습 노트로 정리합니다. 녹음은 외부로 나가지 않습니다.")

tab_rec, tab_up = st.tabs(["🎙 녹음", "📁 파일 업로드"])
with tab_rec:
    recorded = st.audio_input("녹음 버튼을 눌러 강의를 녹음하세요")
with tab_up:
    uploaded = st.file_uploader("강의 녹음 파일 (25MB, 10분 이하)", type=ALLOWED_TYPES)

audio = uploaded or recorded
if audio is not None:
    if st.button("① 받아쓰기", type="primary"):
        name = audio.name if Path(audio.name).suffix else "recording.wav"
        files = {"file": (name, audio.getvalue(), audio.type or "application/octet-stream")}
        with st.spinner("받아쓰는 중..."):
            result, err = call_api("post", "/predict", api_key, timeout=600, files=files,
                                   data={"language": language, "glossary": glossary})
        if err:
            st.error(err)
        else:
            lines = [f"[{mmss(s['start'])}] {s['text']}" for s in result["segments"]] or [result["text"]]
            st.session_state["transcript"] = "\n".join(lines)
            st.session_state["transcribe_info"] = f"오디오 {result['duration_sec']}초 → 받아쓰기 {result['elapsed_sec']}초"
            st.session_state.pop("summary", None)

col_t, col_s = st.columns(2)

with col_t:
    if "transcript" in st.session_state:
        st.subheader("받아쓰기")
        st.caption(st.session_state["transcribe_info"])
        st.text_area("틀린 곳을 고친 뒤 복습 노트를 만드세요", key="transcript", height=420)
        if st.button("② 복습 노트 만들기", type="primary"):
            with st.spinner("복습 노트를 만드는 중..."):
                result, err = call_api("post", "/summarize", api_key, timeout=600,
                                       json={"transcript": st.session_state["transcript"]})
            if err:
                st.error(err)
            else:
                st.session_state["summary"] = result["summary"]
                st.session_state["summary_info"] = f"생성 {result['elapsed_sec']}초"

with col_s:
    if "summary" in st.session_state:
        st.subheader("복습 노트")
        st.caption(st.session_state["summary_info"])
        st.markdown(st.session_state["summary"])
        note = (f"# 강의 복습 노트\n\n{st.session_state['summary']}\n\n---\n\n"
                f"## 받아쓰기 원문\n\n{st.session_state['transcript']}\n")
        st.download_button("⬇️ 복습 노트 내려받기 (.md)", note, file_name="lecture_note.md", mime="text/markdown")
