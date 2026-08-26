import os
import torch
import torch.nn.functional as F
from config import Config
from model import MiniGPT

# ----------------------------------------------------------------------
# 1. 텍스트 생성 전용 함수 (Top-k 및 Temperature 제어)
# ----------------------------------------------------------------------
@torch.no_grad()
def generate_response(model, idx, max_new_tokens, cfg):
    """
    현재까지 누적된 대화 텐서(idx)를 입력받아 다음 글자를 순차적으로 생성합니다.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # 모델의 최대 처리 길이(block_size)를 넘지 않도록 최근 문맥만 슬라이싱
        idx_cond = idx[:, -cfg.block_size:]
        
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # 가장 마지막 시점의 로짓 추출
        
        # Temperature 적용 (창의성/다양성 조절)
        logits = logits / cfg.temperature
        
        # Top-k 필터링 (확률 상위 k개 후보만 남기기)
        if cfg.top_k is not None:
            v, _ = torch.topk(logits, min(cfg.top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        # 생성된 글자를 문맥에 이어붙임
        idx = torch.cat((idx, next_token), dim=1)
        
        # 줄바꿈(\n)이 나오면 한 문장의 대답 생성이 끝난 것으로 보고 조기 종료
        if next_token.item() == 0:  # 줄바꿈 인덱스 처리
            break
            
    return idx


# ----------------------------------------------------------------------
# 2. 멀티턴 챗봇 실행 루프
# ----------------------------------------------------------------------
def chat():
    cfg = Config()

    # 가중치 파일 존재 여부 확인
    if not os.path.exists(cfg.model_save_path):
        print(f"❌ 가중치 파일('{cfg.model_save_path}')을 찾을 수 없습니다. 먼저 train.py를 실행하세요.")
        return

    # 저장된 모델 체크포인트 및 사전 로드
    checkpoint = torch.load(cfg.model_save_path, map_location=cfg.device, weights_only=False)
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]
    unk_id = stoi.get("<unk>", 0)

    # 저장된 사전 크기로 모델의 vocab_size를 동기화
    cfg.vocab_size = len(stoi)

    # 인코딩 / 디코딩 헬퍼 함수
    encode = lambda text: [stoi.get(ch, unk_id) for ch in text]
    decode = lambda ids: "".join([itos.get(i, "") for i in ids])

    # 모델 구조 복원 및 가중치 주입
    model = MiniGPT(cfg).to(cfg.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("=" * 65)
    print("🤖 [한국어 Mini-GPT 멀티턴 챗봇이 시작되었습니다]")
    print(f"• 문맥 허용 길이: 최근 {cfg.block_size}자 기억")
    print("• 대화 초기화: '/clear' 입력 | 종료: 'exit' 또는 'q' 입력")
    print("=" * 65)

    # 이전 대화 기록을 누적 보관하는 대화 히스토리
    chat_history = ""

    while True:
        try:
            user_input = input("\n👤 사용자: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n대화를 종료합니다.")
            break

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "q"]:
            print("챗봇을 종료합니다. 안녕히 가세요!")
            break

        # 대화 기억 리셋 명령어 처리
        if user_input.lower() == "/clear":
            chat_history = ""
            print("🧹 이전 대화 기억이 모두 초기화되었습니다.")
            continue

        # 1) 이전 대화 기록 뒤에 현재 사용자의 발화를 덧붙임
        prompt = chat_history + f"Q: {user_input}\nA:"
        
        # 2) 문맥 창(block_size) 초과 방지: 최근 block_size 글자만 잘라서 모델에 전달
        trimmed_prompt = prompt[-cfg.block_size:]
        input_ids = torch.tensor([encode(trimmed_prompt)], dtype=torch.long, device=cfg.device)

        # 3) 모델 답변 생성
        generated_ids = generate_response(model, input_ids, max_new_tokens=60, cfg=cfg)
        
        # 4) 새로 생성된 답변 토큰만 추출하여 디코딩
        new_tokens = generated_ids[0, input_ids.shape[1]:].tolist()
        bot_response = decode(new_tokens).strip()

        # 답변이 비어있을 경우 예외 처리
        if not bot_response:
            bot_response = "..."

        print(f"🤖 챗봇: {bot_response}")

        # 5) 다음 턴을 위해 이번 턴의 질의응답을 히스토리에 누적
        chat_history += f"Q: {user_input}\nA: {bot_response}\n"

        # 히스토리가 과도하게 커지는 것을 방지 (최대 500자 유지)
        if len(chat_history) > 500:
            chat_history = chat_history[-300:]


if __name__ == "__main__":
    chat()