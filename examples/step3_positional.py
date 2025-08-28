"""
Step 3: Positional Encoding 학습

이 예제에서는 Transformer에서 위치 정보를 인코딩하는 다양한 방법과
그 중요성을 학습합니다.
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
from components.positional import (
    PositionalEncoding, 
    LearnablePositionalEncoding, 
    RelativePositionalEncoding
)
from components.attention import SelfAttention
from utils.visualization import plot_positional_encoding


def demonstrate_positional_encoding_basics():
    """
    Positional Encoding의 기본 개념과 수학적 원리 시연
    """
    print("=" * 60)
    print("Positional Encoding 기본 개념")
    print("=" * 60)
    
    d_model = 64
    max_len = 100
    
    # Sin/Cos 기반 Positional Encoding
    pe = PositionalEncoding(d_model, max_len)
    pe_matrix = pe.get_encoding(max_len)
    
    print(f"모델 차원 (d_model): {d_model}")
    print(f"최대 길이: {max_len}")
    print(f"위치 인코딩 행렬 크기: {pe_matrix.shape}")
    
    # 수학적 공식 설명
    print("\n수학적 공식:")
    print("PE(pos, 2i) = sin(pos / 10000^(2i/d_model))")
    print("PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))")
    
    # 처음 몇 개 값 계산 과정 보여주기
    print("\n계산 과정 예시 (pos=10, dim=0,1,2,3):")
    pos = 10
    for i in range(4):
        if i % 2 == 0:  # 짝수 인덱스 (sin)
            div_term = 10000 ** (i / d_model)
            value = np.sin(pos / div_term)
            print(f"PE({pos}, {i}) = sin({pos} / 10000^({i}/{d_model})) = sin({pos} / {div_term:.4f}) = {value:.6f}")
        else:  # 홀수 인덱스 (cos)
            div_term = 10000 ** ((i-1) / d_model)
            value = np.cos(pos / div_term)
            print(f"PE({pos}, {i}) = cos({pos} / 10000^({i-1}/{d_model})) = cos({pos} / {div_term:.4f}) = {value:.6f}")
    
    # 실제 계산된 값과 비교
    print("\n실제 계산된 값:")
    actual_values = pe_matrix[pos, :4]
    for i, val in enumerate(actual_values):
        print(f"PE({pos}, {i}) = {val:.6f}")
    
    # 시각화
    plot_positional_encoding(pe_matrix[:50], "Sin/Cos Positional Encoding")
    
    return pe_matrix


def analyze_positional_encoding_properties():
    """
    Positional Encoding의 중요한 특성들 분석
    """
    print("\n" + "=" * 60)
    print("Positional Encoding 특성 분석")
    print("=" * 60)
    
    d_model = 64
    max_len = 100
    
    pe = PositionalEncoding(d_model, max_len)
    pe_matrix = pe.get_encoding(max_len)
    
    # 1. 주기성 분석
    print("1. 주기성 분석")
    print("-" * 30)
    
    # 다양한 주파수 성분 시각화
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    positions = np.arange(max_len)
    
    # 저주파 성분 (큰 주기)
    low_freq_dim = 0
    div_term_low = 10000 ** (low_freq_dim / d_model)
    low_freq_pattern = np.sin(positions / div_term_low)
    
    axes[0, 0].plot(positions, low_freq_pattern)
    axes[0, 0].set_title(f'저주파 성분 (dim {low_freq_dim})')
    axes[0, 0].set_xlabel('Position')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 고주파 성분 (작은 주기)
    high_freq_dim = d_model - 2
    div_term_high = 10000 ** (high_freq_dim / d_model)
    high_freq_pattern = np.sin(positions / div_term_high)
    
    axes[0, 1].plot(positions, high_freq_pattern)
    axes[0, 1].set_title(f'고주파 성분 (dim {high_freq_dim})')
    axes[0, 1].set_xlabel('Position')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2. 위치별 유사도 분석
    print("2. 위치별 유사도 분석")
    print("-" * 30)
    
    # 특정 위치들 간의 유사도 계산
    reference_positions = [0, 10, 25, 50]
    similarity_matrix = np.zeros((len(reference_positions), max_len))
    
    for i, ref_pos in enumerate(reference_positions):
        ref_vector = pe_matrix[ref_pos:ref_pos+1, :]
        similarities = torch.cosine_similarity(ref_vector, pe_matrix, dim=1)
        similarity_matrix[i] = similarities.numpy()
        
        axes[1, 0].plot(similarities.numpy(), label=f'위치 {ref_pos}')
    
    axes[1, 0].set_title('기준 위치와의 코사인 유사도')
    axes[1, 0].set_xlabel('Position')
    axes[1, 0].set_ylabel('Cosine Similarity')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 3. 상대적 위치 관계 분석
    print("3. 상대적 위치 관계 분석")
    print("-" * 30)
    
    # 일정한 거리의 위치들 간 유사도
    distances = range(1, 21)
    avg_similarities = []
    
    for dist in distances:
        similarities = []
        for pos in range(max_len - dist):
            sim = torch.cosine_similarity(
                pe_matrix[pos:pos+1, :], 
                pe_matrix[pos+dist:pos+dist+1, :], 
                dim=1
            )
            similarities.append(sim.item())
        avg_similarities.append(np.mean(similarities))
    
    axes[1, 1].plot(distances, avg_similarities, 'o-')
    axes[1, 1].set_title('거리별 평균 유사도')
    axes[1, 1].set_xlabel('Distance')
    axes[1, 1].set_ylabel('Average Cosine Similarity')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 주요 발견사항 출력
    print("주요 발견사항:")
    print(f"- 인접한 위치들의 평균 유사도: {avg_similarities[0]:.3f}")
    print(f"- 거리 5의 평균 유사도: {avg_similarities[4]:.3f}")
    print(f"- 거리 20의 평균 유사도: {avg_similarities[-1]:.3f}")


def compare_positional_encoding_methods():
    """
    다양한 Positional Encoding 방법들 비교
    """
    print("\n" + "=" * 60)
    print("다양한 Positional Encoding 방법 비교")
    print("=" * 60)
    
    d_model = 64
    max_len = 50
    batch_size = 1
    
    # 더미 입력 (모든 위치에 같은 값)
    dummy_input = torch.ones(batch_size, max_len, d_model)
    
    # 1. Sin/Cos Positional Encoding
    sin_cos_pe = PositionalEncoding(d_model, max_len, dropout=0.0)
    
    # 2. 학습 가능한 Positional Encoding
    learnable_pe = LearnablePositionalEncoding(d_model, max_len, dropout=0.0)
    
    # 3. 상대적 Positional Encoding
    relative_pe = RelativePositionalEncoding(d_model)
    
    with torch.no_grad():
        # Sin/Cos 결과
        sin_cos_output = sin_cos_pe(dummy_input.clone())
        sin_cos_encoding = sin_cos_output[0] - dummy_input[0]  # 순수 인코딩만 추출
        
        # 학습 가능한 인코딩 결과 (초기화된 상태)
        learnable_output = learnable_pe(dummy_input.clone())
        learnable_encoding = learnable_output[0] - dummy_input[0]
        
        # 상대적 인코딩
        relative_encoding = relative_pe(max_len)[0, :, :]  # 첫 번째 query 위치
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Sin/Cos Encoding
    im1 = axes[0].imshow(sin_cos_encoding.T, cmap='RdBu_r', aspect='auto')
    axes[0].set_title('Sin/Cos Positional Encoding')
    axes[0].set_xlabel('Position')
    axes[0].set_ylabel('Dimension')
    plt.colorbar(im1, ax=axes[0])
    
    # 학습 가능한 Encoding
    im2 = axes[1].imshow(learnable_encoding.T, cmap='RdBu_r', aspect='auto')
    axes[1].set_title('Learnable Positional Encoding\n(초기화 상태)')
    axes[1].set_xlabel('Position')
    axes[1].set_ylabel('Dimension')
    plt.colorbar(im2, ax=axes[1])
    
    # 상대적 Encoding (첫 번째 위치 기준)
    im3 = axes[2].imshow(relative_encoding.T, cmap='RdBu_r', aspect='auto')
    axes[2].set_title('Relative Positional Encoding\n(Position 0 기준)')
    axes[2].set_xlabel('Position')
    axes[2].set_ylabel('Dimension')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.show()
    
    # 특성 비교
    print("각 방법의 특성:")
    print("1. Sin/Cos Encoding:")
    print("   - 고정된 패턴, 학습되지 않음")
    print("   - 무한한 길이의 시퀀스에 대해 일관된 패턴")
    print("   - 상대적 위치 관계를 잘 표현")
    
    print("2. Learnable Encoding:")
    print("   - 학습 가능한 파라미터")
    print("   - 특정 태스크에 맞게 최적화 가능")
    print("   - 최대 길이 제한 있음")
    
    print("3. Relative Encoding:")
    print("   - 절대 위치가 아닌 상대적 관계에 집중")
    print("   - 더 유연한 위치 표현")
    print("   - 다양한 길이의 시퀀스에 더 잘 일반화")


def demonstrate_importance_of_positional_encoding():
    """
    Positional Encoding의 중요성을 실제 어텐션 패턴으로 보여주기
    """
    print("\n" + "=" * 60)
    print("Positional Encoding의 중요성")
    print("=" * 60)
    
    d_model = 64
    seq_len = 10
    
    # 동일한 임베딩을 가진 시퀀스 생성
    identical_embeddings = torch.ones(1, seq_len, d_model)
    
    # Self-Attention 모델
    attention_model = SelfAttention(d_model, dropout=0.0)
    
    # Positional Encoding
    pe = PositionalEncoding(d_model, seq_len, dropout=0.0)
    
    with torch.no_grad():
        # 1. Positional Encoding 없이
        output_no_pe, attention_no_pe = attention_model(
            identical_embeddings, return_attention=True
        )
        
        # 2. Positional Encoding 있이
        embeddings_with_pe = pe(identical_embeddings.clone())
        output_with_pe, attention_with_pe = attention_model(
            embeddings_with_pe, return_attention=True
        )
    
    # 어텐션 패턴 비교
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # PE 없는 경우
    im1 = axes[0].imshow(attention_no_pe[0].numpy(), cmap='Blues')
    axes[0].set_title('어텐션 패턴\n(Positional Encoding 없음)')
    axes[0].set_xlabel('Key Position')
    axes[0].set_ylabel('Query Position')
    plt.colorbar(im1, ax=axes[0])
    
    # PE 있는 경우
    im2 = axes[1].imshow(attention_with_pe[0].numpy(), cmap='Blues')
    axes[1].set_title('어텐션 패턴\n(Positional Encoding 있음)')
    axes[1].set_xlabel('Key Position')
    axes[1].set_ylabel('Query Position')
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.show()
    
    # 결과 분석
    print("결과 분석:")
    print("1. Positional Encoding 없는 경우:")
    attention_entropy_no_pe = -torch.sum(
        attention_no_pe * torch.log(attention_no_pe + 1e-9), dim=-1
    ).mean().item()
    print(f"   - 평균 어텐션 엔트로피: {attention_entropy_no_pe:.3f}")
    print("   - 모든 위치에 균등하게 어텐션 (위치 구분 불가)")
    
    print("2. Positional Encoding 있는 경우:")
    attention_entropy_with_pe = -torch.sum(
        attention_with_pe * torch.log(attention_with_pe + 1e-9), dim=-1
    ).mean().item()
    print(f"   - 평균 어텐션 엔트로피: {attention_entropy_with_pe:.3f}")
    print("   - 위치에 따른 차별화된 어텐션 패턴")
    
    # 대각선 집중도 분석
    diag_attention_no_pe = torch.diag(attention_no_pe[0]).mean().item()
    diag_attention_with_pe = torch.diag(attention_with_pe[0]).mean().item()
    
    print(f"\n자기 자신에 대한 평균 어텐션:")
    print(f"   - PE 없음: {diag_attention_no_pe:.3f}")
    print(f"   - PE 있음: {diag_attention_with_pe:.3f}")


def explore_positional_encoding_frequency():
    """
    Positional Encoding의 주파수 성분과 그 의미 탐구
    """
    print("\n" + "=" * 60)
    print("Positional Encoding 주파수 분석")
    print("=" * 60)
    
    d_model = 128
    max_len = 200
    
    pe = PositionalEncoding(d_model, max_len)
    pe_matrix = pe.get_encoding(max_len)
    
    # 주파수 성분 분석
    frequencies = []
    wavelengths = []
    
    for i in range(0, d_model, 2):  # 짝수 인덱스만 (sin 성분)
        div_term = 10000 ** (i / d_model)
        frequency = 1 / div_term
        wavelength = 2 * np.pi * div_term
        
        frequencies.append(frequency)
        wavelengths.append(wavelength)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 주파수 스펙트럼
    axes[0, 0].semilogy(range(len(frequencies)), frequencies, 'o-')
    axes[0, 0].set_title('주파수 스펙트럼')
    axes[0, 0].set_xlabel('Dimension Index (짝수)')
    axes[0, 0].set_ylabel('Frequency (log scale)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 파장 분포
    axes[0, 1].plot(range(len(wavelengths)), wavelengths, 'o-')
    axes[0, 1].set_title('파장 분포')
    axes[0, 1].set_xlabel('Dimension Index (짝수)')
    axes[0, 1].set_ylabel('Wavelength')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 다양한 주파수 성분 시각화
    positions = np.arange(100)
    selected_dims = [0, 10, 20, 40, 60]
    
    for dim in selected_dims:
        div_term = 10000 ** (dim / d_model)
        sin_wave = np.sin(positions / div_term)
        axes[1, 0].plot(sin_wave, label=f'Dim {dim} (λ={2*np.pi*div_term:.1f})', alpha=0.8)
    
    axes[1, 0].set_title('다양한 주파수 성분')
    axes[1, 0].set_xlabel('Position')
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 주파수별 위치 분해능
    resolution_analysis = []
    
    for i, freq in enumerate(frequencies[:20]):  # 처음 20개 주파수
        # 한 주기 내에서 구분 가능한 위치의 수
        wavelength = wavelengths[i]
        resolution = max_len / wavelength if wavelength < max_len else max_len
        resolution_analysis.append(resolution)
    
    axes[1, 1].bar(range(len(resolution_analysis)), resolution_analysis)
    axes[1, 1].set_title('주파수별 위치 분해능')
    axes[1, 1].set_xlabel('Frequency Component')
    axes[1, 1].set_ylabel('Position Resolution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("주파수 분석 결과:")
    print(f"- 최고 주파수: {max(frequencies):.6f}")
    print(f"- 최저 주파수: {min(frequencies):.6f}")
    print(f"- 최단 파장: {min(wavelengths):.2f}")
    print(f"- 최장 파장: {max(wavelengths):.2f}")
    print("\n의미:")
    print("- 고주파 성분: 인접한 위치들을 구분")
    print("- 저주파 성분: 긴 범위의 위치 관계 표현")
    print("- 다양한 스케일의 위치 정보를 동시에 인코딩")


def main():
    """
    메인 실행 함수
    """
    print("Positional Encoding 학습 프로그램을 시작합니다!")
    print("이 프로그램은 Transformer에서 위치 정보를 인코딩하는 방법을 학습합니다.\n")
    
    try:
        # 1. 기본 개념 시연
        demonstrate_positional_encoding_basics()
        
        # 2. 특성 분석
        analyze_positional_encoding_properties()
        
        # 3. 다양한 방법 비교
        compare_positional_encoding_methods()
        
        # 4. 중요성 시연
        demonstrate_importance_of_positional_encoding()
        
        # 5. 주파수 분석
        explore_positional_encoding_frequency()
        
        print("\n" + "=" * 60)
        print("Step 3 학습 완료!")
        print("=" * 60)
        print("주요 학습 내용:")
        print("1. Positional Encoding의 수학적 원리 (sin/cos 함수)")
        print("2. 다양한 주파수 성분과 그 의미")
        print("3. 위치별 유사도와 상대적 관계")
        print("4. 다양한 Positional Encoding 방법 비교")
        print("5. Positional Encoding의 중요성과 효과")
        print("6. 주파수 스펙트럼과 위치 분해능")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
