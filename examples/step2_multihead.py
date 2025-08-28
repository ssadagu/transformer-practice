"""
Step 2: Multi-Head Attention 학습

이 예제에서는 Multi-Head Attention의 작동 원리와 
여러 헤드가 어떻게 다른 정보를 포착하는지 학습합니다.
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
from components.multi_head import MultiHeadAttention, MultiHeadSelfAttention, attention_head_analysis


def visualize_multi_head_attention(attention_weights, tokens=None, title="Multi-Head Attention"):
    """
    Multi-Head Attention의 모든 헤드를 시각화
    
    Args:
        attention_weights: 어텐션 가중치 (num_heads, seq_len, seq_len)
        tokens: 토큰 리스트
        title: 플롯 제목
    """
    num_heads, seq_len, _ = attention_weights.shape
    
    if tokens is None:
        tokens = [f"T{i}" for i in range(seq_len)]
    
    # 서브플롯 계산 (4x2 또는 적절한 배치)
    cols = 4
    rows = (num_heads + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_heads):
        row = i // cols
        col = i % cols
        
        # 각 헤드의 어텐션 가중치 시각화
        im = axes[row, col].imshow(attention_weights[i], cmap='Blues', aspect='auto')
        axes[row, col].set_title(f'Head {i+1}')
        axes[row, col].set_xticks(range(len(tokens)))
        axes[row, col].set_yticks(range(len(tokens)))
        axes[row, col].set_xticklabels(tokens, rotation=45)
        axes[row, col].set_yticklabels(tokens)
        
        # 컬러바 추가
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
    
    # 빈 서브플롯 숨기기
    for i in range(num_heads, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def demonstrate_multi_head_concept():
    """
    Multi-Head Attention의 기본 개념 시연
    """
    print("=" * 60)
    print("Multi-Head Attention 기본 개념")
    print("=" * 60)
    
    d_model = 64
    num_heads = 8
    seq_len = 6
    
    # 예제 문장: "The cat sat on the mat"
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    
    # 의미적 임베딩 생성 (단순화된 예시)
    embeddings = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],  # "The" - 관사
        [0.0, 1.0, 0.0, 0.0],  # "cat" - 명사/주어
        [0.0, 0.0, 1.0, 0.0],  # "sat" - 동사
        [0.0, 0.0, 0.0, 1.0],  # "on" - 전치사
        [1.0, 0.0, 0.0, 0.0],  # "the" - 관사 (첫 번째와 유사)
        [0.0, 0.8, 0.0, 0.0],  # "mat" - 명사 (cat과 유사하지만 다름)
    ], dtype=torch.float32)
    
    # d_model 차원으로 확장
    embeddings = torch.cat([embeddings, torch.zeros(seq_len, d_model - 4)], dim=1)
    embeddings = embeddings.unsqueeze(0)  # 배치 차원 추가
    
    print(f"입력 임베딩 크기: {embeddings.shape}")
    print(f"토큰들: {tokens}")
    print(f"헤드 개수: {num_heads}")
    print(f"각 헤드의 차원 (d_k): {d_model // num_heads}")
    
    # Multi-Head Attention 모델 생성
    multi_head = MultiHeadAttention(d_model, num_heads)
    
    # 순전파 및 어텐션 가중치 획득
    with torch.no_grad():
        output, attention_weights = multi_head(embeddings, embeddings, embeddings, return_attention=True)
    
    print(f"출력 크기: {output.shape}")
    print(f"어텐션 가중치 크기: {attention_weights.shape}")
    
    # 각 헤드의 어텐션 패턴 시각화
    attention_np = attention_weights[0].cpu().numpy()  # 첫 번째 배치
    visualize_multi_head_attention(attention_np, tokens, "Multi-Head Attention 패턴")
    
    return attention_np


def analyze_head_specialization():
    """
    각 헤드가 어떻게 다른 특성을 학습하는지 분석
    """
    print("\n" + "=" * 60)
    print("헤드별 특성 분석")
    print("=" * 60)
    
    d_model = 64
    num_heads = 8
    
    # 다양한 패턴의 시퀀스 생성
    patterns = {
        "순차적": torch.arange(6 * d_model, dtype=torch.float32).reshape(1, 6, d_model),
        "대칭적": torch.tensor([[1, 2, 3, 3, 2, 1]]).float().unsqueeze(-1).expand(1, 6, d_model),
        "반복적": torch.tensor([[1, 2, 1, 2, 1, 2]]).float().unsqueeze(-1).expand(1, 6, d_model),
    }
    
    multi_head = MultiHeadAttention(d_model, num_heads)
    
    fig, axes = plt.subplots(len(patterns), 1, figsize=(15, 4 * len(patterns)))
    if len(patterns) == 1:
        axes = [axes]
    
    for idx, (pattern_name, pattern_input) in enumerate(patterns.items()):
        print(f"\n{pattern_name} 패턴 분석:")
        
        with torch.no_grad():
            _, attention_weights = multi_head(pattern_input, pattern_input, pattern_input, return_attention=True)
        
        attention_np = attention_weights[0].cpu().numpy()
        
        # 헤드별 특성 분석
        analysis = attention_head_analysis(attention_np)
        
        print("헤드별 특성:")
        for head_name, metrics in analysis.items():
            print(f"  {head_name}: 엔트로피={metrics['entropy']:.3f}, "
                  f"대각선 집중도={metrics['diagonal_attention']:.3f}")
        
        # 평균 어텐션 패턴 시각화
        avg_attention = np.mean(attention_np, axis=0)
        im = axes[idx].imshow(avg_attention, cmap='Blues')
        axes[idx].set_title(f'{pattern_name} 패턴 - 평균 어텐션')
        axes[idx].set_xlabel('Key Position')
        axes[idx].set_ylabel('Query Position')
        plt.colorbar(im, ax=axes[idx])
    
    plt.tight_layout()
    plt.show()


def compare_head_numbers():
    """
    헤드 개수에 따른 성능 변화 비교
    """
    print("\n" + "=" * 60)
    print("헤드 개수에 따른 어텐션 패턴 변화")
    print("=" * 60)
    
    d_model = 64
    seq_len = 8
    head_counts = [1, 2, 4, 8]
    
    # 복잡한 입력 패턴 생성
    input_pattern = torch.randn(1, seq_len, d_model)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, num_heads in enumerate(head_counts):
        multi_head = MultiHeadAttention(d_model, num_heads)
        
        with torch.no_grad():
            _, attention_weights = multi_head(input_pattern, input_pattern, input_pattern, return_attention=True)
        
        # 모든 헤드의 평균 어텐션
        avg_attention = attention_weights[0].mean(dim=0).cpu().numpy()
        
        im = axes[i].imshow(avg_attention, cmap='Blues')
        axes[i].set_title(f'헤드 개수: {num_heads}')
        axes[i].set_xlabel('Key Position')
        axes[i].set_ylabel('Query Position')
        plt.colorbar(im, ax=axes[i])
    
    plt.suptitle('헤드 개수에 따른 평균 어텐션 패턴')
    plt.tight_layout()
    plt.show()


def demonstrate_attention_heads_diversity():
    """
    어텐션 헤드들이 어떻게 다양한 정보를 포착하는지 시연
    """
    print("\n" + "=" * 60)
    print("어텐션 헤드의 다양성 분석")
    print("=" * 60)
    
    d_model = 128
    num_heads = 8
    seq_len = 10
    
    # 구조화된 입력 생성 (의존 관계가 있는 시퀀스)
    # 예: 주어-동사-목적어 구조
    structured_input = torch.zeros(1, seq_len, d_model)
    
    # 위치별로 다른 특성 부여
    for i in range(seq_len):
        if i % 3 == 0:  # 주어 위치
            structured_input[0, i, :20] = 1.0
        elif i % 3 == 1:  # 동사 위치
            structured_input[0, i, 20:40] = 1.0
        else:  # 목적어 위치
            structured_input[0, i, 40:60] = 1.0
    
    multi_head = MultiHeadAttention(d_model, num_heads)
    
    with torch.no_grad():
        _, attention_weights = multi_head(structured_input, structured_input, structured_input, return_attention=True)
    
    attention_np = attention_weights[0].cpu().numpy()
    
    # 각 헤드가 다른 패턴을 학습했는지 확인
    print("헤드별 어텐션 패턴 다양성:")
    
    head_similarities = np.zeros((num_heads, num_heads))
    for i in range(num_heads):
        for j in range(num_heads):
            # 코사인 유사도 계산
            flat_i = attention_np[i].flatten()
            flat_j = attention_np[j].flatten()
            similarity = np.dot(flat_i, flat_j) / (np.linalg.norm(flat_i) * np.linalg.norm(flat_j))
            head_similarities[i, j] = similarity
    
    # 헤드 간 유사도 시각화
    plt.figure(figsize=(10, 8))
    im = plt.imshow(head_similarities, cmap='RdYlBu_r')
    plt.title('헤드 간 어텐션 패턴 유사도')
    plt.xlabel('헤드 번호')
    plt.ylabel('헤드 번호')
    
    # 각 셀에 값 표시
    for i in range(num_heads):
        for j in range(num_heads):
            plt.text(j, i, f'{head_similarities[i, j]:.2f}', 
                    ha='center', va='center', color='black' if head_similarities[i, j] > 0.5 else 'white')
    
    plt.colorbar(im, label='코사인 유사도')
    plt.tight_layout()
    plt.show()
    
    # 가장 다른 두 헤드의 패턴 비교
    off_diagonal = head_similarities.copy()
    np.fill_diagonal(off_diagonal, 1.0)  # 대각선을 1로 채워서 제외
    min_idx = np.unravel_index(np.argmin(off_diagonal), off_diagonal.shape)
    
    print(f"가장 다른 패턴을 보이는 헤드: {min_idx[0]+1}번과 {min_idx[1]+1}번")
    print(f"유사도: {head_similarities[min_idx]:.3f}")
    
    # 두 헤드 비교 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    im1 = axes[0].imshow(attention_np[min_idx[0]], cmap='Blues')
    axes[0].set_title(f'헤드 {min_idx[0]+1}')
    plt.colorbar(im1, ax=axes[0])
    
    im2 = axes[1].imshow(attention_np[min_idx[1]], cmap='Blues')
    axes[1].set_title(f'헤드 {min_idx[1]+1}')
    plt.colorbar(im2, ax=axes[1])
    
    plt.suptitle('가장 다른 어텐션 패턴을 보이는 두 헤드 비교')
    plt.tight_layout()
    plt.show()


def main():
    """
    메인 실행 함수
    """
    print("Multi-Head Attention 학습 프로그램을 시작합니다!")
    print("이 프로그램은 Multi-Head Attention이 어떻게 다양한 정보를 포착하는지 학습합니다.\n")
    
    try:
        # 1. Multi-Head Attention 기본 개념
        demonstrate_multi_head_concept()
        
        # 2. 헤드별 특성 분석
        analyze_head_specialization()
        
        # 3. 헤드 개수에 따른 변화
        compare_head_numbers()
        
        # 4. 헤드의 다양성 분석
        demonstrate_attention_heads_diversity()
        
        print("\n" + "=" * 60)
        print("Step 2 학습 완료!")
        print("=" * 60)
        print("주요 학습 내용:")
        print("1. Multi-Head Attention의 구조와 원리")
        print("2. 여러 헤드가 병렬로 다른 정보를 포착하는 방식")
        print("3. 헤드별 특성 분석 (엔트로피, 집중도 등)")
        print("4. 헤드 개수가 어텐션 패턴에 미치는 영향")
        print("5. 헤드 간 다양성과 상호 보완성")
        print("6. 각 헤드가 학습하는 다른 언어적 패턴들")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
