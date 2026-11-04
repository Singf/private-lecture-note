# 받아쓰기 평가 결과

- 클립 길이 : 178.0초
- 정규화 : 띄어쓰기·문장부호·밑줄 제거, 영문 소문자
- 원문 CER : 표기 차이도 오류로 셈 / 표기 통일 CER : `data/aliases.txt`로 같은 소리의 다른 표기를 맞춘 뒤 셈
- 용어 사전 : ChatGPT, GPT, Generative, Pre-trained, Transformer, fine tuning, Attention, Embedding, Softmax

| 모델 | 용어 사전 | 원문 CER | 표기 통일 CER | 용어 적중 | 처리 시간 |
|---|---|---|---|---|---|
| `openai/whisper-large-v3-turbo` | 없음 | 14.36% | 5.57% | 13/30 (43%) | 14.2초 |
| `openai/whisper-large-v3-turbo` | 있음 | 12.27% | 3.83% | 19/30 (63%) | 13.8초 |
| `imTak/whisper_large_v3_turbo_Korean2` | 없음 | 35.07% | 20.45% | 0/30 (0%) | 11.9초 |
| `imTak/whisper_large_v3_turbo_Korean2` | 있음 | 66.93% | 56.05% | 7/30 (23%) | 16.6초 |
| `openai/whisper-large-v3` | 없음 | 13.75% | 5.40% | 13/30 (43%) | 65.3초 |
| `openai/whisper-large-v3` | 있음 | 12.97% | 4.61% | 15/30 (50%) | 64.5초 |
| `openai/whisper-medium` | 없음 | 12.01% | 5.13% | 16/30 (53%) | 48.3초 |
| `openai/whisper-medium` | 있음 | 9.05% | 3.48% | 22/30 (73%) | 45.8초 |
| `openai/whisper-small` | 없음 | 13.93% | 5.66% | 13/30 (43%) | 25.4초 |
| `openai/whisper-small` | 있음 | 12.18% | 3.92% | 20/30 (67%) | 25.5초 |
