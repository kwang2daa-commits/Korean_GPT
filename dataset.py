import os
import urllib.request
from typing import List, Tuple
import torch
from config import Config

class DataManager:
    """한국어 텍스트를 숫자로 변환(Tokenize)하고 학습용 배치를 쪼개주는 매니저"""
    def __init__(self, config: Config):
        self.config = config
        self.raw_text = self._prepare_data()
        
        # [Step 1] 어휘 사전(Vocabulary) 구축
        # 데이터에 등장하는 모든 고유 글자를 중복 없이 뽑아 가나다순으로 정렬
        chars = sorted(list(set(self.raw_text)))
        self.config.vocab_size = len(chars)
        
        # 글자 -> 숫자 매핑 사전 (예: '가' -> 10)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        # 숫자 -> 글자 매핑 사전 (예: 10 -> '가')
        self.itos = {i: ch for i, ch in enumerate(chars)}
        
        # [Step 2] 전체 텍스트를 숫자 텐서로 변환 후 Train/Val 분할
        data_tensor = torch.tensor(self.encode(self.raw_text), dtype=torch.long)
        n = int(self.config.train_ratio * len(data_tensor))
        self.train_data = data_tensor[:n] # 95% 학습용
        self.val_data = data_tensor[n:]   # 5% 검증용

    def _prepare_data(self) -> str:
        """CSV 파일을 읽어서 대화 형식 ('\nQ: 질문\nA: 답변\n')의 긴 문자열로 변환"""
        if not os.path.exists(self.config.data_path):
            print("• 데이터셋이 없어 웹에서 자동으로 다운로드합니다...")
            urllib.request.urlretrieve(self.config.data_url, self.config.data_path)
            
        dialogues = []
        with open(self.config.data_path, "r", encoding="utf-8") as f:
            lines = f.readlines()[1:] # CSV 맨 윗줄 헤더 제외
            for line in lines:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    q, a = parts[0].strip(), parts[1].strip()
                    # 챗봇이 Q를 보면 A를 떠올리도록 문맥 템플릿 생성
                    dialogues.append(f"\nQ: {q}\nA: {a}\n")
        return "".join(dialogues)

    def encode(self, text: str) -> List[int]:
        """사람의 한글 문장을 컴퓨터 숫자 리스트로 변환 (예: '안녕' -> [152, 340])"""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, tokens: List[int]) -> str:
        """컴퓨터 숫자 리스트를 다시 사람이 읽는 한글로 복원 (예: [152, 340] -> '안녕')"""
        return "".join([self.itos[i] for i in tokens])

    def get_batch(self, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        학습용 문제집(X)과 정답지(Y)를 무작위로 추출
        - X (입력 문맥) : [오늘 날씨]
        - Y (다음 글자 정답): [늘 날씨가] (X보다 정확히 1글자 뒤로 밀린 시점)
        """
        data = self.train_data if split == "train" else self.val_data
        # 무작위 시작 인덱스 batch_size개 추출
        ix = torch.randint(len(data) - self.config.block_size, (self.config.batch_size,))
        x = torch.stack([data[i : i + self.config.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + self.config.block_size + 1] for i in ix])
        return x.to(self.config.device), y.to(self.config.device)