"""
Step 1: Self-Attention 메커니즘 학습

이 예제에서는 Self-Attention의 작동 원리를 시각화하고 이해해봅니다.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# 상위 디렉토리의 components 모듈 임포트
sys.path.append(str(Path(__file__).parent.parent))
from components.attention import SelfAttention, scaled_dot_product_attention


def visualize_attention_matrix(attention_weights, tokens=None, title="Self-Attention Weights"):
    """
    어텐션 가중치 행렬을 히트맵으로 시각화
    
    Args:
        attention_weights: 어텐션 가중치 numpy 배열 (seq_len, seq_len)
        tokens: 토큰 리스트 (선택적)
        title: 플롯 제목
    """
    plt.figure(figsize=(10, 8))
    
    if tokens is None:
        tokens = [f"Token_{i}" for i in range(attention_weights.shape[0])]
    
    # 히트맵 생성
    sns.heatmap(
        attention_weights,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=tokens,
        yticklabels=tokens,
        cbar_kws={'label': 'Attention Weight'}
    )
    
    plt.title(title)
    plt.xlabel('Key/Value Tokens')
    plt.ylabel('Query Tokens')
    plt.tight_layout()
    plt.show()


def demonstrate_attention_mechanism():
    """
    Self-Attention 메커니즘의 단계별 과정을 시연
    """
    print("=" * 60)
    print("Self-Attention 메커니즘 단계별 학습")
    print("=" * 60)
    
    # 1. 간단한 예제 설정
    d_model = 64
    seq_len = 5
    
    # 간단한 단어 임베딩 생성 (예: "I love natural language processing")
    tokens = ["I", "love", "natural", "language", "processing"]
    
    # 의미적으로 연관된 임베딩 생성 (실제로는 학습된 임베딩을 사용)
    embeddings = torch.tensor([
        [1.0, 0.0, 0.0, 0.5],  # "I" - 주어
        [0.0, 1.0, 0.0, 0.3],  # "love" - 동사
        [0.0, 0.0, 1.0, 0.8],  # "natural" - 형용사
        [0.0, 0.0, 1.0, 0.9],  # "language" - 명사 (natural과 유사)
        [0.0, 0.2, 0.8, 0.7],  # "processing" - 명사 (language와 유사)
    ], dtype=torch.float32)
    
    # d_model 차원으로 확장
    embeddings = torch.cat([embeddings, torch.zeros(seq_len, d_model - 4)], dim=1)
    embeddings = embeddings.unsqueeze(0)  # 배치 차원 추가
    
    print(f"입력 임베딩 크기: {embeddings.shape}")
    print(f"토큰들: {tokens}")
    
    # 2. Self-Attention 모델 생성
    attention_model = SelfAttention(d_model)
    
    # 3. Query, Key, Value 행렬 생성 과정 시연
    print("\n1단계: Query, Key, Value 행렬 생성")
    print("-" * 40)
    
    with torch.no_grad():
        Q = attention_model.query_linear(embeddings)
        K = attention_model.key_linear(embeddings)
        V = attention_model.value_linear(embeddings)
        
        print(f"Query (Q) 크기: {Q.shape}")
        print(f"Key (K) 크기: {K.shape}")
        print(f"Value (V) 크기: {V.shape}")
    
    # 4. Attention Score 계산 과정
    print("\n2단계: Attention Score 계산 (QK^T / √d_k)")
    print("-" * 40)
    
    attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_model, dtype=torch.float32))
    print(f"Attention Scores 크기: {attention_scores.shape}")
    print(f"Attention Scores (첫 번째 배치):")
    print(attention_scores[0].detach().numpy().round(3))
    
    # 5. Softmax 적용
    print("\n3단계: Softmax 적용하여 확률 분포 생성")
    print("-" * 40)
    
    attention_weights = torch.softmax(attention_scores, dim=-1)
    print(f"Attention Weights 크기: {attention_weights.shape}")
    print("각 행의 합이 1인지 확인:", attention_weights[0].sum(dim=-1).detach().numpy().round(3))
    
    # 6. 최종 출력 계산
    print("\n4단계: Value와 가중합 계산")
    print("-" * 40)
    
    output = torch.matmul(attention_weights, V)
    print(f"최종 출력 크기: {output.shape}")
    
    # 7. 어텐션 가중치 시각화
    print("\n5단계: 어텐션 가중치 시각화")
    print("-" * 40)
    
    attention_np = attention_weights[0].detach().numpy()
    visualize_attention_matrix(attention_np, tokens, "Self-Attention Weights 예시")
    
    return attention_np


def compare_different_inputs():
    """
    다양한 입력에 대한 어텐션 패턴 비교
    """
    print("\n" + "=" * 60)
    print("다양한 입력 패턴에 대한 어텐션 비교")
    print("=" * 60)
    
    d_model = 32
    attention_model = SelfAttention(d_model)
    
    # 케이스 1: 순차적 패턴
    print("\n케이스 1: 순차적 패턴")
    sequential_input = torch.arange(6 * d_model, dtype=torch.float32).reshape(1, 6, d_model)
    with torch.no_grad():
        _, seq_attention = attention_model(sequential_input, return_attention=True)
    
    # 케이스 2: 반복 패턴
    print("케이스 2: 반복 패턴")
    repeated_input = torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0, 2.0]).unsqueeze(0).unsqueeze(-1)
    repeated_input = repeated_input.expand(1, 6, d_model)
    with torch.no_grad():
        _, rep_attention = attention_model(repeated_input, return_attention=True)
    
    # 케이스 3: 무작위 패턴
    print("케이스 3: 무작위 패턴")
    random_input = torch.randn(1, 6, d_model)
    with torch.no_grad():
        _, rand_attention = attention_model(random_input, return_attention=True)
    
    # 시각화 비교
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    cases = [
        (seq_attention[0].numpy(), "순차적 패턴"),
        (rep_attention[0].numpy(), "반복 패턴"),
        (rand_attention[0].numpy(), "무작위 패턴")
    ]
    
    for i, (attention, title) in enumerate(cases):
        im = axes[i].imshow(attention, cmap='Blues')
        axes[i].set_title(title)
        axes[i].set_xlabel('Key/Value Position')
        axes[i].set_ylabel('Query Position')
        plt.colorbar(im, ax=axes[i])
    
    plt.tight_layout()
    plt.show()


def attention_analysis():
    """
    어텐션 메커니즘의 특성 분석
    """
    print("\n" + "=" * 60)
    print("어텐션 메커니즘 특성 분석")
    print("=" * 60)
    
    # 1. 어텐션이 어떻게 관련성을 포착하는지 보여주기
    d_model = 8
    
    # 의도적으로 유사한 벡터 생성
    similar_vectors = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 첫 번째와 유사
        [0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],  # 두 번째와 유사
    ]).unsqueeze(0)
    
    # 간단한 어텐션 계산
    Q = similar_vectors
    K = similar_vectors
    V = similar_vectors
    
    output, attention_weights = scaled_dot_product_attention(Q, K, V)
    
    print("유사한 벡터들 간의 어텐션:")
    attention_np = attention_weights[0].detach().numpy()
    
    tokens = ["Vec1", "Vec2", "Vec1_similar", "Vec2_similar"]
    visualize_attention_matrix(attention_np, tokens, "벡터 유사성에 따른 어텐션")
    
    # 2. 스케일링의 중요성 보여주기
    print("\n스케일링 팩터의 영향:")
    d_k_values = [1, 4, 16, 64]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, d_k in enumerate(d_k_values):
        # 스케일링 팩터 변경
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(d_k)
        attention = torch.softmax(scores, dim=-1)
        
        im = axes[i].imshow(attention[0].numpy(), cmap='Blues')
        axes[i].set_title(f'√d_k = {np.sqrt(d_k):.1f}')
        plt.colorbar(im, ax=axes[i])
    
    plt.suptitle('스케일링 팩터가 어텐션 분포에 미치는 영향')
    plt.tight_layout()
    plt.show()


def main():
    """
    메인 실행 함수
    """
    print("Self-Attention 학습 프로그램을 시작합니다!")
    print("이 프로그램은 Transformer의 핵심인 Self-Attention을 단계별로 학습합니다.\n")
    
    try:
        # 1. 기본 어텐션 메커니즘 시연
        demonstrate_attention_mechanism()
        
        # 2. 다양한 입력 패턴 비교
        compare_different_inputs()
        
        # 3. 어텐션 특성 분석
        attention_analysis()
        
        print("\n" + "=" * 60)
        print("Step 1 학습 완료!")
        print("=" * 60)
        print("주요 학습 내용:")
        print("1. Self-Attention의 Query, Key, Value 개념")
        print("2. Attention Score 계산 과정 (QK^T / √d_k)")
        print("3. Softmax를 통한 확률 분포 생성")
        print("4. Value와의 가중합을 통한 최종 출력")
        print("5. 다양한 입력 패턴에서의 어텐션 동작")
        print("6. 스케일링 팩터의 중요성")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
