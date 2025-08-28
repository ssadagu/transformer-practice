"""
완전한 Transformer 데모

이 스크립트는 지금까지 구현한 모든 Transformer 구성 요소를 종합하여
실제 동작하는 예제를 보여줍니다.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import time

# 상위 디렉토리의 components 모듈 임포트
sys.path.append(str(Path(__file__).parent.parent))

from components.attention import SelfAttention
from components.multi_head import MultiHeadAttention
from components.positional import PositionalEncoding
from components.feedforward import FeedForward
from components.encoder import TransformerEncoder
from utils.visualization import (
    plot_attention_weights,
    plot_multi_head_attention,
    plot_positional_encoding,
    plot_transformer_architecture
)


class SimpleLanguageModel(nn.Module):
    """
    간단한 언어 모델 (Encoder-only)
    
    주어진 시퀀스에서 다음 토큰을 예측하는 모델
    """
    
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=4, max_seq_len=128):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Transformer Encoder
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len
        )
        
        # 언어 모델링 헤드
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        # 손실 함수
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # 패딩 토큰 무시
    
    def forward(self, input_ids, labels=None):
        """
        순전파
        
        Args:
            input_ids: 입력 토큰 ID (batch_size, seq_len)
            labels: 정답 레이블 (선택적)
            
        Returns:
            logits: 예측 로짓
            loss: 손실 (labels가 제공된 경우)
        """
        # Encoder 통과
        hidden_states = self.encoder(input_ids)
        
        # 로짓 계산
        logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            # 다음 토큰 예측을 위해 시프트
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 손실 계산
            loss = self.criterion(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1)
            )
        
        return logits, loss
    
    def generate(self, input_ids, max_length=50, temperature=1.0):
        """
        텍스트 생성
        
        Args:
            input_ids: 시작 토큰들
            max_length: 최대 생성 길이
            temperature: 생성 다양성 조절
            
        Returns:
            generated_ids: 생성된 토큰 ID들
        """
        self.eval()
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length - input_ids.size(1)):
                # 현재까지의 시퀀스로 예측
                logits, _ = self.forward(generated)
                
                # 마지막 위치의 로짓
                next_token_logits = logits[0, -1, :] / temperature
                
                # 샘플링
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # 시퀀스에 추가
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                
                # 종료 토큰이면 중단
                if next_token.item() == 2:  # <EOS> 토큰
                    break
        
        return generated


def create_toy_dataset():
    """
    간단한 장난감 데이터셋 생성
    
    패턴을 학습할 수 있는 간단한 시퀀스들을 생성
    """
    # 간단한 어휘
    vocab = {
        '<PAD>': 0, '<SOS>': 1, '<EOS>': 2,
        'a': 3, 'b': 4, 'c': 5, 'd': 6, 'e': 7,
        'x': 8, 'y': 9, 'z': 10
    }
    
    id_to_token = {v: k for k, v in vocab.items()}
    
    # 패턴이 있는 시퀀스들 생성
    patterns = [
        # 반복 패턴
        [1, 3, 4, 3, 4, 3, 4, 2],  # <SOS> a b a b a b <EOS>
        [1, 5, 6, 5, 6, 5, 6, 2],  # <SOS> c d c d c d <EOS>
        
        # 순차 패턴
        [1, 3, 4, 5, 6, 7, 2],     # <SOS> a b c d e <EOS>
        [1, 7, 6, 5, 4, 3, 2],     # <SOS> e d c b a <EOS>
        
        # 대칭 패턴
        [1, 3, 4, 5, 4, 3, 2],     # <SOS> a b c b a <EOS>
        [1, 8, 9, 10, 9, 8, 2],    # <SOS> x y z y x <EOS>
    ]
    
    # 패턴 반복 및 변형
    dataset = []
    for _ in range(100):
        for pattern in patterns:
            # 약간의 노이즈 추가
            if np.random.random() < 0.8:  # 80% 확률로 원본 패턴
                dataset.append(pattern.copy())
            else:  # 20% 확률로 변형
                modified = pattern.copy()
                if len(modified) > 3:
                    idx = np.random.randint(1, len(modified) - 1)
                    modified[idx] = np.random.randint(3, 11)
                dataset.append(modified)
    
    # 패딩
    max_len = max(len(seq) for seq in dataset)
    padded_dataset = []
    for seq in dataset:
        padded = seq + [0] * (max_len - len(seq))
        padded_dataset.append(padded)
    
    return torch.tensor(padded_dataset), vocab, id_to_token


def train_simple_model():
    """
    간단한 모델 훈련 데모
    """
    print("=" * 60)
    print("간단한 Transformer 언어 모델 훈련")
    print("=" * 60)
    
    # 데이터셋 생성
    data, vocab, id_to_token = create_toy_dataset()
    print(f"데이터셋 크기: {data.shape}")
    print(f"어휘 크기: {len(vocab)}")
    print(f"예제 시퀀스: {[id_to_token[id.item()] for id in data[0] if id.item() != 0]}")
    
    # 모델 생성
    model = SimpleLanguageModel(
        vocab_size=len(vocab),
        d_model=128,
        num_heads=4,
        num_layers=3
    )
    
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    
    # 옵티마이저
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 훈련
    model.train()
    losses = []
    
    print("\n훈련 시작...")
    for epoch in range(50):
        total_loss = 0
        
        # 미니배치로 훈련
        for i in range(0, len(data), 16):
            batch = data[i:i+16]
            
            # 순전파
            logits, loss = model(batch, labels=batch)
            
            # 역전파
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / (len(data) // 16)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")
    
    print("훈련 완료!")
    
    # 훈련 과정 시각화
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('훈련 손실 변화')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return model, vocab, id_to_token


def demonstrate_attention_patterns(model, vocab, id_to_token):
    """
    훈련된 모델의 어텐션 패턴 시연
    """
    print("\n" + "=" * 60)
    print("어텐션 패턴 분석")
    print("=" * 60)
    
    # 테스트 시퀀스
    test_sequence = [1, 3, 4, 5, 4, 3, 2]  # <SOS> a b c b a <EOS>
    test_tokens = [id_to_token[id] for id in test_sequence]
    test_input = torch.tensor(test_sequence).unsqueeze(0)
    
    print(f"테스트 시퀀스: {' '.join(test_tokens)}")
    
    # 어텐션 가중치 추출
    model.eval()
    with torch.no_grad():
        _, all_attention = model.encoder(test_input, return_attention=True)
    
    # 각 레이어의 어텐션 시각화
    num_layers = len(all_attention)
    fig, axes = plt.subplots(1, num_layers, figsize=(5 * num_layers, 4))
    
    if num_layers == 1:
        axes = [axes]
    
    for layer_idx, layer_attention in enumerate(all_attention):
        # 모든 헤드의 평균
        avg_attention = layer_attention[0].mean(dim=0).numpy()
        
        im = axes[layer_idx].imshow(avg_attention, cmap='Blues')
        axes[layer_idx].set_title(f'Layer {layer_idx + 1}')
        axes[layer_idx].set_xticks(range(len(test_tokens)))
        axes[layer_idx].set_yticks(range(len(test_tokens)))
        axes[layer_idx].set_xticklabels(test_tokens, rotation=45)
        axes[layer_idx].set_yticklabels(test_tokens)
        
        plt.colorbar(im, ax=axes[layer_idx], fraction=0.046, pad=0.04)
    
    plt.suptitle('레이어별 어텐션 패턴 (대칭 시퀀스)', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # 어텐션 패턴 분석
    print("\n어텐션 패턴 분석:")
    for layer_idx, layer_attention in enumerate(all_attention):
        avg_attention = layer_attention[0].mean(dim=0)
        
        # 대각선 집중도
        diagonal_attention = torch.diag(avg_attention).mean().item()
        
        # 대칭성 분석 (대칭 시퀀스이므로)
        symmetry_score = torch.mean((avg_attention - avg_attention.T) ** 2).item()
        
        print(f"Layer {layer_idx + 1}:")
        print(f"  대각선 집중도: {diagonal_attention:.3f}")
        print(f"  대칭성 점수: {symmetry_score:.3f} (낮을수록 대칭)")


def demonstrate_text_generation(model, vocab, id_to_token):
    """
    텍스트 생성 데모
    """
    print("\n" + "=" * 60)
    print("텍스트 생성 데모")
    print("=" * 60)
    
    # 다양한 시작 토큰으로 생성
    start_sequences = [
        [1, 3],      # <SOS> a
        [1, 5],      # <SOS> c
        [1, 8, 9],   # <SOS> x y
    ]
    
    for start_seq in start_sequences:
        start_tokens = [id_to_token[id] for id in start_seq]
        print(f"\n시작 시퀀스: {' '.join(start_tokens)}")
        
        # 여러 번 생성 (다양성 확인)
        for temp in [0.5, 1.0, 1.5]:
            start_input = torch.tensor(start_seq).unsqueeze(0)
            generated = model.generate(start_input, max_length=10, temperature=temp)
            
            generated_tokens = [id_to_token[id.item()] for id in generated[0]]
            print(f"  Temperature {temp}: {' '.join(generated_tokens)}")


def analyze_learned_representations(model, vocab, id_to_token):
    """
    학습된 표현 분석
    """
    print("\n" + "=" * 60)
    print("학습된 표현 분석")
    print("=" * 60)
    
    # 토큰 임베딩 추출
    embeddings = model.encoder.embedding.weight.data
    
    # 특수 토큰 제외하고 분석
    regular_tokens = {k: v for k, v in vocab.items() if v >= 3}
    
    print("토큰별 임베딩 유사도:")
    print("-" * 30)
    
    # 코사인 유사도 계산
    similarities = {}
    for token1, id1 in regular_tokens.items():
        for token2, id2 in regular_tokens.items():
            if id1 < id2:  # 중복 방지
                emb1 = embeddings[id1]
                emb2 = embeddings[id2]
                
                similarity = torch.cosine_similarity(emb1, emb2, dim=0).item()
                similarities[(token1, token2)] = similarity
    
    # 유사도 높은 순으로 정렬
    sorted_similarities = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    
    print("가장 유사한 토큰 쌍들:")
    for (token1, token2), sim in sorted_similarities[:5]:
        print(f"  {token1} - {token2}: {sim:.3f}")
    
    # 임베딩 시각화 (2D 투영)
    from sklearn.decomposition import PCA
    
    # PCA로 2D 투영
    token_embeddings = embeddings[3:].numpy()  # 특수 토큰 제외
    token_names = [k for k, v in vocab.items() if v >= 3]
    
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(token_embeddings)
    
    # 시각화
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], s=100, alpha=0.7)
    
    for i, token in enumerate(token_names):
        plt.annotate(token, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                    xytext=(5, 5), textcoords='offset points')
    
    plt.title('토큰 임베딩 2D 투영 (PCA)')
    plt.xlabel(f'PC1 (설명 분산: {pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'PC2 (설명 분산: {pca.explained_variance_ratio_[1]:.2%})')
    plt.grid(True, alpha=0.3)
    plt.show()


def run_complete_demo():
    """
    완전한 데모 실행
    """
    print("🚀 Transformer 완전 데모 시작!")
    print("이 데모는 지금까지 구현한 모든 구성 요소를 종합합니다.\n")
    
    try:
        # 1. 모델 훈련
        model, vocab, id_to_token = train_simple_model()
        
        # 2. 어텐션 패턴 분석
        demonstrate_attention_patterns(model, vocab, id_to_token)
        
        # 3. 텍스트 생성
        demonstrate_text_generation(model, vocab, id_to_token)
        
        # 4. 학습된 표현 분석
        try:
            from sklearn.decomposition import PCA
            analyze_learned_representations(model, vocab, id_to_token)
        except ImportError:
            print("sklearn이 설치되지 않아 임베딩 분석을 건너뜁니다.")
        
        print("\n" + "🎉" * 20)
        print("완전한 Transformer 데모 성공적으로 완료!")
        print("🎉" * 20)
        
        print("\n다음 학습 단계:")
        print("1. 더 복잡한 데이터셋으로 실험")
        print("2. Decoder 블록 추가하여 완전한 Transformer 구현")
        print("3. 실제 텍스트 데이터로 사전 훈련")
        print("4. BERT, GPT 등의 변형 모델 구현")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_complete_demo()
