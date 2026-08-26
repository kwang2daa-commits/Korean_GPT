from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class CausalSelfAttentionHead(nn.Module):
    """단일 어텐션 헤드: 이전 글자들을 돌아보며 시선(가중치)을 분배하는 돋보기 1개"""
    def __init__(self, config: Config, head_size: int):
        super().__init__()
        # Q: 내가 찾고 싶은 정보는 무엇인가?
        self.q = nn.Linear(config.n_embd, head_size, bias=False)
        # K: 내가 어떤 정보를 가지고 있는가?
        self.k = nn.Linear(config.n_embd, head_size, bias=False)
        # V: 내가 전달할 실제 핵심 내용은 무엇인가?
        self.v = nn.Linear(config.n_embd, head_size, bias=False)
        
        # Causal Mask: 미래 글자를 미리 훔쳐보지 못하게 가리는 삼각형 차단막
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)
        self.head_size = head_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        
        # 1) Q와 K의 내적을 통해 각 글자 간의 관련도(궁합 점수) 계산
        scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
        # 2) 미래 시점의 점수를 -무한대(-inf)로 밀어버려 참조 차단
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # 3) 소프트맥스를 통해 관련도 점수를 합이 100%(1.0)인 확률로 변환
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        # 4) 확률 가중치를 실제 내용(V)에 곱해 문맥이 반영된 벡터 생성
        return attn_weights @ v

class MultiHeadAttention(nn.Module):
    """여러 개의 헤드를 병렬로 묶어 문맥을 다양한 관점에서 동시에 분석"""
    def __init__(self, config: Config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList([CausalSelfAttentionHead(config, head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 모든 헤드의 분석 결과를 옆으로 합침 (Concat)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class TransformerBlock(nn.Module):
    """트랜스포머 1개 층: [어텐션 + 잔차연결] + [피드포워드 + 잔차연결]"""
    def __init__(self, config: Config):
        super().__init__()
        self.sa = MultiHeadAttention(config) # 문맥 소통 계층
        self.ffwd = nn.Sequential(          # 심층 추론 계층 (4배 확장 후 비선형 변환)
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )
        self.ln1 = nn.LayerNorm(config.n_embd) # Pre-LN 정규화 1
        self.ln2 = nn.LayerNorm(config.n_embd) # Pre-LN 정규화 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN과 잔차 연결 (x = x + SubLayer(LN(x)))
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    """전체 GPT 언어 모델 조립체"""
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)     # 글자 의미 임베딩
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)    # 글자 위치 임베딩
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.n_layer)]) # 블록 적층
        self.ln_f = nn.LayerNorm(config.n_embd)                          # 최종 출력 정규화
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)       # 단어 점수 산출 헤드

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        # 의미 벡터와 위치 벡터를 더해 입력 구성
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x)) # [Batch, Seq_Len, Vocab_Size]

        loss = None
        if targets is not None:
            # 정답과 예측 점수 사이의 오답 벌점(Cross-Entropy Loss) 계산
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int, stop_char_id: Optional[int] = None) -> torch.Tensor:
        """프롬프트(idx) 뒤로 글자를 스스로 하나씩 덧붙이며 문장을 완성하는 함수"""
        for _ in range(max_new_tokens):
            # 문맥 창(block_size)을 초과하지 않도록 최근 토큰만 슬라이싱
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            # 가장 마지막 시점의 점수를 Temperature로 스케일링
            logits = logits[:, -1, :] / self.config.temperature
            
            # Top-K 필터링: 상위 K개에 들지 못한 오답 후보는 점수를 -무한대로 밀어버림
            if self.config.top_k is not None:
                v, _ = torch.topk(logits, min(self.config.top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
                
            # 확률 분포로 변환 후 주사위를 굴려 1글자 추첨(Sampling)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # 답변 종료 문자(엔터 등)를 만나면 즉시 생성 종료
            if stop_char_id is not None and idx_next.item() == stop_char_id:
                break
            idx = torch.cat((idx, idx_next), dim=1)
        return idx