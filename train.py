import os
import copy
import torch
from config import Config
from dataset import DataManager
from model import MiniGPT

# ----------------------------------------------------------------------
# 1. Train / Val Loss 채점 함수
# ----------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model, dm, eval_iters=20):
    """
    평가 모드에서 Train 및 Val 데이터셋의 평균 손실을 채점합니다.
    """
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dm.get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ----------------------------------------------------------------------
# 2. 메인 학습 루프
# ----------------------------------------------------------------------
def train():
    cfg = Config()
    dm = DataManager(cfg)
    model = MiniGPT(cfg).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=cfg.learning_rate, 
        weight_decay=cfg.weight_decay
    )

    # 이전 가중치가 있으면 불러와서 추가 학습 진행
    if os.path.exists(cfg.model_save_path):
        print(f"🔄 기존 가중치 파일('{cfg.model_save_path}')을 불러옵니다.")
        checkpoint = torch.load(cfg.model_save_path, map_location=cfg.device, weights_only=False)
        try:
            model.load_state_dict(checkpoint["model_state"])
            print("👉 이전 학습 가중치를 성공적으로 주입하여 '추가 학습'을 시작합니다.")
        except RuntimeError:
            print("⚠️ 모델 규격 변경으로 처음부터 새로 학습합니다.")
    else:
        print("🌱 저장된 가중치가 없습니다. 처음부터 새로 학습을 시작합니다.")

    print("=" * 65)
    print(f"🚀 학습 시작 | 데이터: '{cfg.data_path}' | 최대 반복: {cfg.max_iters}")
    print(f"• Patience 허용치: 연속 {cfg.early_stop_patience}회 개선 실패 시 자동 정지")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Patience 추적 및 최적 모델 보관 변수
    # ------------------------------------------------------------------
    best_val_loss = float('inf')   # 역대 최저 Val Loss
    best_model_state = None        # 가장 우수했던 시점의 모델 두뇌
    patience_counter = 0           # 갱신 실패 횟수 카운터

    model.train()
    for iter_step in range(cfg.max_iters):

        # 주기적인 손실 채점
        if iter_step % cfg.eval_interval == 0 or iter_step == cfg.max_iters - 1:
            losses = estimate_loss(model, dm, eval_iters=20)
            train_loss = losses['train']
            val_loss = losses['val']

            # 신기록 판정: 이전 최저점보다 min_delta 이상 내려갔는지 확인
            if val_loss < (best_val_loss - cfg.min_delta):
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict()) # 최적 가중치 백업
                patience_counter = 0                                 # 카운터 초기화
                status_msg = "⭐ (최저 Val Loss 경신!)"
            else:
                patience_counter += 1
                status_msg = f"⏳ (개선 없음 {patience_counter}/{cfg.early_stop_patience})"

            print(f"Step {iter_step:4d}/{cfg.max_iters} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} {status_msg}")

            # Patience 초과 검사 (연속으로 개선되지 않으면 즉시 루프 탈출)
            if patience_counter >= cfg.early_stop_patience:
                print("=" * 65)
                print(f"🛑 Val Loss가 {cfg.early_stop_patience}회 연속 개선되지 않아 과적합 방지를 위해 조기 종료합니다.")
                print(f"👉 이 데이터셋에서 도달한 최적의 Val Loss: {best_val_loss:.4f}")
                break

        # 미니배치 학습 진행
        xb, yb = dm.get_batch("train")
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # ------------------------------------------------------------------
    # 가장 성적이 좋았던 시점(최저 Val Loss)의 가중치로 영구 저장
    # ------------------------------------------------------------------
    save_state = best_model_state if best_model_state is not None else model.state_dict()
    checkpoint = {
        "model_state": save_state,
        "stoi": dm.stoi,
        "itos": dm.itos,
        "config": cfg
    }
    torch.save(checkpoint, cfg.model_save_path)
    print("=" * 65)
    print(f"✅ 최적 상태 가중치 파일 저장 완료 -> '{cfg.model_save_path}'")
    print("=" * 65)


if __name__ == "__main__":
    train()