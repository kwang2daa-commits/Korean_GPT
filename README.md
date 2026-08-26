저장소(Repository)에 바로 커밋해서 사용할 수 있는 **`README.md`** 파일입니다.

전체 아키텍처 원리, 모듈별 구조, 설치 및 실행 방법, 하이퍼파라미터 튜닝 팁까지 체계적으로 정리되어 있습니다.

---

```markdown
# 🤖 Korean Mini-GPT (밑바닥부터 만드는 한국어 디코더 LLM)

PyTorch 기초 문법만을 사용하여 외부 라이브러리(Hugging Face, Transformers 등) 의존 없이 **디코더 전용 트랜스포머(Decoder-only Transformer)** 아키텍처를 밑바닥(From Scratch)부터 구현한 한국어 언어 모델 및 대화형 챗봇 프로젝트입니다.

---

## 📌 1. 프로젝트 핵심 특징

* **순수 PyTorch 기반 아키텍처**: Causal Self-Attention, Multi-Head Attention, Pre-LN, Feed-Forward Network(FFN), Residual Connection을 직접 구현.
* **클린 모듈화 아키텍처**: 설정(`config`), 데이터 파이프라인(`dataset`), 모델 엔진(`model`), 훈련(`train`), 대화 추론(`chat`)으로 관심사를 명확히 분리.
* **한국어 음절 단위 토크나이저**: 별도 토크나이저 패키지 없이 한국어 텍스트로부터 어휘 사전(`Vocab`)을 자동 구축하여 인코딩/디코딩 처리.
* **지도 미세조정(SFT) 대화 템플릿**: `\nQ: ... \nA: ...` 형태의 인과적 프롬프팅 구조와 줄바꿈(`\n`) Stop Token 감지를 통한 자동 답변 종료 지원.
* **샘플링 제어 파이프라인**: Temperature(0.1~2.0) 및 Top-K 필터링 기반의 텍스트 생성 지원.

---

## 🏛️ 2. 시스템 아키텍처 및 데이터 흐름

```text
[입력 문자열] "오늘 날씨"
       │
       ▼ (dataset.py: KoreanCorpusManager)
[정수 토큰 인덱스] [15, 82, 301, ...] ──> Shape: [Batch, Seq_Len]
       │
       ▼ (model.py: MiniGPT)
┌────────────────────────────────────────────────────────┐
│  토큰 임베딩 (Tok Emb) + 위치 임베딩 (Pos Emb)           │
│  Shape: [Batch, Seq_Len, n_embd]                       │
└────────────────────────────────────────────────────────┘
       │
       ▼ (N개 TransformerBlock 순차 통과)
┌────────────────────────────────────────────────────────┐
│  1. Pre-LayerNorm ──> Multi-Head Causal Self-Attention │
│     └─ Residual Add (x = x + Attn(LN(x)))              │
│                                                        │
│  2. Pre-LayerNorm ──> Feed-Forward Network (4x GELU)   │
│     └─ Residual Add (x = x + FFN(LN(x)))               │
└────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────┐
│  Final LayerNorm ──> Language Modeling Head (Linear)   │
│  Shape: [Batch, Seq_Len, vocab_size] (Logits 점수)      │
└────────────────────────────────────────────────────────┘
       │
  ┌────┴──────────────────────────┐
  ▼ (학습 시: train.py)           ▼ (추론 시: chat.py)
Cross-Entropy Loss 계산        Temperature / Top-K 스케일링
  └─> 역전파 & AdamW 업데이트     └─> Softmax & Multinomial 샘플링
                                  └─> 다음 글자 이어붙이기 (Autoregressive)

```

---

## 📂 3. 프로젝트 파일 구성

```text
korean_gpt/
├── config.py       # 모델 체급, 학습 스케줄, 생성 파라미터 통합 제어 (Config)
├── dataset.py      # 한국어 말뭉치 로드, Vocab 사전 생성, 슬라이딩 배치 추출기
├── model.py        # Scaled Dot-Product, MHA, FFN, MiniGPT 아키텍처 및 생성 루프
├── train.py        # 미니배치 학습 루프, 검증 손실(Val Loss) 측정, 체크포인트 저장
├── chat.py         # 저장된 모델 가중치를 불러와 터미널에서 실시간 질의응답
└── README.md       # 프로젝트 문서

```

---

## ⚙️ 4. 시작하기 (Quick Start)

### **1) 필수 환경 설치**

Python 3.8 이상 환경에서 PyTorch만 설치하면 실행 가능합니다.

```bash
pip install torch

```

### **2) 모델 사전 학습 (Pre-training / SFT)**

기본적으로 한국어 Q&A 데이터셋을 자동으로 내려받아 학습을 진행하고 `korean_gpt_weights.pt` 파일로 저장합니다.

```bash
python train.py

```

* **출력 예시**:
```text
🚀 학습 시작 (Device: cuda, Vocab: 932자)
Step    0/2500 | Train Loss: 6.8374
Step  250/2500 | Train Loss: 2.8912
Step  500/2500 | Train Loss: 1.8450
...
Step 2500/2500 | Train Loss: 0.6210
✅ 학습 완료! 가중치 저장됨 -> korean_gpt_weights.pt

```



### **3) 실시간 챗봇 대화 실행**

학습된 체크포인트를 로드하여 터미널에서 대화합니다.

```bash
python chat.py

```

* **대화 인터페이스 예시**:
```text
==================================================
🤖 챗봇이 준비되었습니다! (종료: q)
==================================================

👤 사용자: 오늘 날씨 어때?
🤖 챗봇: 맑고 따뜻한 날씨예요.

👤 사용자: 심심하다
🤖 챗봇: 저랑 재미있는 이야기 나눠요.

```



---

## 🎛️ 5. 하이퍼파라미터 튜닝 가이드 (`config.py`)

신경망 코드를 수정할 필요 없이 `config.py`의 값만 변경하여 실험할 수 있습니다.

| 파라미터 | 기본값 | 설명 | 권장 튜닝 팁 |
| --- | --- | --- | --- |
| `block_size` | `64` | 한 번에 처리할 최대 문맥 길이 (Context Window) | 긴 대화를 원할 경우 `128` 또는 `256`으로 확장 |
| `n_embd` | `128` | 임베딩 및 은닉층 차원 수 | GPU 환경에서는 `256` 또는 `512`로 상향 |
| `n_layer` | `4` | 적층할 트랜스포머 블록 개수 | 복잡한 추론을 원할 경우 `6` ~ `8`개로 증설 |
| `n_head` | `4` | 멀티 헤드 어텐션 개수 | `n_embd`의 약수로 설정 필수 (`n_embd % n_head == 0`) |
| `temperature` | `0.6` | 생성 확률 스케일링 척도 | 낮을수록(0.2) 정형적이고 안전한 문장, 높을수록(1.0) 창의적인 문장 |
| `top_k` | `5` | 상위 K개 확률 후보군 제한 | 문맥에 맞지 않는 엉뚱한 오답 토큰 차단 |

---

## 💡 6. 커스텀 데이터 학습 방법

본인의 소설, 일기, 문서(`.txt`) 또는 다른 대화 데이터셋으로 학습시키려면:

1. 텍스트 파일을 프로젝트 폴더에 배치 (예: `my_custom_data.txt`)
2. `config.py`의 `data_path`를 변경:
```python
data_path: str = "my_custom_data.txt"

```


3. `python train.py`를 실행하여 새로운 도메인의 가중치를 생성합니다.

```

```