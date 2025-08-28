"""
Transformer 시각화 유틸리티

이 모듈은 Transformer의 다양한 구성 요소를 시각화하는 도구들을 제공합니다.
한글 폰트 설정이 자동으로 적용됩니다.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches

# 한글 폰트 설정 자동 적용
try:
    from .font_setup import setup_korean_font
    setup_korean_font()
except ImportError:
    # font_setup 모듈이 없는 경우 기본 설정
    import platform
    if platform.system() == 'Darwin':  # macOS
        plt.rcParams['font.family'] = 'AppleGothic'
    elif platform.system() == 'Windows':
        plt.rcParams['font.family'] = 'Malgun Gothic'
    else:  # Linux
        plt.rcParams['font.family'] = 'DejaVu Sans'
    
    plt.rcParams['axes.unicode_minus'] = False


def plot_attention_weights(attention_weights, tokens_src=None, tokens_tgt=None, 
                         title="Attention Weights", figsize=(10, 8)):
    """
    어텐션 가중치를 히트맵으로 시각화
    
    Args:
        attention_weights: 어텐션 가중치 (seq_len_tgt, seq_len_src)
        tokens_src: 소스 토큰 리스트
        tokens_tgt: 타겟 토큰 리스트
        title: 플롯 제목
        figsize: 피겨 크기
    """
    plt.figure(figsize=figsize)
    
    if tokens_src is None:
        tokens_src = [f"S{i}" for i in range(attention_weights.shape[1])]
    if tokens_tgt is None:
        tokens_tgt = [f"T{i}" for i in range(attention_weights.shape[0])]
    
    # 히트맵 생성
    sns.heatmap(
        attention_weights,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=tokens_src,
        yticklabels=tokens_tgt,
        cbar_kws={'label': 'Attention Weight'}
    )
    
    plt.title(title)
    plt.xlabel('Source Tokens (Key/Value)')
    plt.ylabel('Target Tokens (Query)')
    plt.tight_layout()
    plt.show()


def plot_multi_head_attention(attention_weights, tokens=None, title="Multi-Head Attention", 
                            figsize=(16, 12)):
    """
    Multi-Head Attention의 모든 헤드를 한 번에 시각화
    
    Args:
        attention_weights: 어텐션 가중치 (num_heads, seq_len, seq_len)
        tokens: 토큰 리스트
        title: 플롯 제목
        figsize: 피겨 크기
    """
    num_heads, seq_len, _ = attention_weights.shape
    
    if tokens is None:
        tokens = [f"T{i}" for i in range(seq_len)]
    
    # 적절한 서브플롯 배치 계산
    cols = 4
    rows = (num_heads + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(num_heads):
        row = i // cols
        col = i % cols
        
        im = axes[row, col].imshow(attention_weights[i], cmap='Blues', aspect='auto')
        axes[row, col].set_title(f'Head {i+1}')
        axes[row, col].set_xticks(range(len(tokens)))
        axes[row, col].set_yticks(range(len(tokens)))
        axes[row, col].set_xticklabels(tokens, rotation=45, ha='right')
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


def plot_positional_encoding(pe_matrix, title="Positional Encoding", figsize=(15, 10)):
    """
    Positional Encoding을 다양한 방식으로 시각화
    
    Args:
        pe_matrix: 위치 인코딩 행렬 (seq_len, d_model)
        title: 플롯 제목
        figsize: 피겨 크기
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # 1. 전체 히트맵
    im1 = axes[0, 0].imshow(pe_matrix.T, cmap='RdBu_r', aspect='auto')
    axes[0, 0].set_title('Encoding Heatmap')
    axes[0, 0].set_xlabel('Position')
    axes[0, 0].set_ylabel('Dimension')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. 처음 몇 개 차원의 패턴
    for i in range(min(8, pe_matrix.size(1))):
        axes[0, 1].plot(pe_matrix[:, i].numpy(), label=f'Dim {i}', alpha=0.7)
    axes[0, 1].set_title('First 8 Dimensions')
    axes[0, 1].set_xlabel('Position')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 짝수/홀수 차원 분리
    even_dims = pe_matrix[:, ::2]  # 짝수 차원 (sin)
    odd_dims = pe_matrix[:, 1::2]  # 홀수 차원 (cos)
    
    axes[0, 2].plot(even_dims[:, 0].numpy(), label='Sin (dim 0)', color='blue')
    axes[0, 2].plot(odd_dims[:, 0].numpy(), label='Cos (dim 1)', color='red')
    if even_dims.size(1) > 1:
        axes[0, 2].plot(even_dims[:, 1].numpy(), label='Sin (dim 2)', color='blue', alpha=0.6)
        axes[0, 2].plot(odd_dims[:, 1].numpy(), label='Cos (dim 3)', color='red', alpha=0.6)
    axes[0, 2].set_title('Sin/Cos Patterns')
    axes[0, 2].set_xlabel('Position')
    axes[0, 2].set_ylabel('Value')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 위치별 유사도 (위치 0 기준)
    pos_0 = pe_matrix[0:1, :]
    similarities = torch.cosine_similarity(pos_0, pe_matrix, dim=1)
    axes[1, 0].plot(similarities.numpy())
    axes[1, 0].set_title('Similarity with Position 0')
    axes[1, 0].set_xlabel('Position')
    axes[1, 0].set_ylabel('Cosine Similarity')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 주파수 스펙트럼
    seq_len, d_model = pe_matrix.shape
    freqs = []
    for i in range(0, min(d_model, 10), 2):
        div_term = 10000 ** (i / d_model)
        freqs.append(1 / div_term)
    
    axes[1, 1].bar(range(len(freqs)), freqs)
    axes[1, 1].set_title('Frequency Components')
    axes[1, 1].set_xlabel('Dimension Index')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_yscale('log')
    
    # 6. 거리별 유사도
    max_dist = min(20, seq_len // 2)
    distances = []
    similarities_by_dist = []
    
    for dist in range(1, max_dist + 1):
        if dist < seq_len:
            sim = torch.cosine_similarity(pe_matrix[:-dist], pe_matrix[dist:], dim=1)
            distances.append(dist)
            similarities_by_dist.append(sim.mean().item())
    
    axes[1, 2].plot(distances, similarities_by_dist, 'o-')
    axes[1, 2].set_title('Similarity by Distance')
    axes[1, 2].set_xlabel('Distance')
    axes[1, 2].set_ylabel('Average Similarity')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def animate_attention_over_layers(attention_weights_list, tokens=None, save_path=None):
    """
    레이어별 어텐션 가중치 변화를 애니메이션으로 시각화
    
    Args:
        attention_weights_list: 레이어별 어텐션 가중치 리스트
        tokens: 토큰 리스트
        save_path: 애니메이션 저장 경로 (선택적)
    """
    if tokens is None:
        seq_len = attention_weights_list[0].shape[0]
        tokens = [f"T{i}" for i in range(seq_len)]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    def animate(frame):
        ax.clear()
        attention = attention_weights_list[frame]
        
        im = ax.imshow(attention, cmap='Blues', aspect='auto')
        ax.set_title(f'Layer {frame + 1} Attention')
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
        
        return [im]
    
    anim = FuncAnimation(fig, animate, frames=len(attention_weights_list), 
                        interval=1000, blit=False, repeat=True)
    
    if save_path:
        anim.save(save_path, writer='pillow', fps=1)
    
    plt.show()
    return anim


def plot_transformer_architecture(d_model=512, num_heads=8, num_layers=6, figsize=(12, 10)):
    """
    Transformer 아키텍처를 다이어그램으로 시각화
    
    Args:
        d_model: 모델 차원
        num_heads: 어텐션 헤드 수
        num_layers: 레이어 수
        figsize: 피겨 크기
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # 색상 정의
    colors = {
        'embedding': '#FFE6E6',
        'attention': '#E6F3FF',
        'feedforward': '#E6FFE6',
        'norm': '#FFF2E6',
        'output': '#F0E6FF'
    }
    
    # 구성 요소 높이 및 간격
    component_height = 0.8
    layer_spacing = 1.2
    
    y_start = 0
    
    # 입력 임베딩
    rect = patches.Rectangle((1, y_start), 8, component_height, 
                           linewidth=1, edgecolor='black', facecolor=colors['embedding'])
    ax.add_patch(rect)
    ax.text(5, y_start + component_height/2, 'Input Embedding + Positional Encoding', 
           ha='center', va='center', fontsize=10, weight='bold')
    
    y_start += layer_spacing
    
    # Encoder 레이어들
    for i in range(num_layers):
        # Multi-Head Attention
        rect = patches.Rectangle((1, y_start), 8, component_height, 
                               linewidth=1, edgecolor='black', facecolor=colors['attention'])
        ax.add_patch(rect)
        ax.text(5, y_start + component_height/2, f'Multi-Head Attention\n({num_heads} heads)', 
               ha='center', va='center', fontsize=9)
        
        y_start += layer_spacing
        
        # Layer Norm
        rect = patches.Rectangle((2, y_start), 6, component_height/2, 
                               linewidth=1, edgecolor='black', facecolor=colors['norm'])
        ax.add_patch(rect)
        ax.text(5, y_start + component_height/4, 'Layer Norm', 
               ha='center', va='center', fontsize=8)
        
        y_start += layer_spacing/2
        
        # Feed Forward
        rect = patches.Rectangle((1, y_start), 8, component_height, 
                               linewidth=1, edgecolor='black', facecolor=colors['feedforward'])
        ax.add_patch(rect)
        ax.text(5, y_start + component_height/2, f'Feed Forward\n(d_model={d_model})', 
               ha='center', va='center', fontsize=9)
        
        y_start += layer_spacing
        
        # Layer Norm
        rect = patches.Rectangle((2, y_start), 6, component_height/2, 
                               linewidth=1, edgecolor='black', facecolor=colors['norm'])
        ax.add_patch(rect)
        ax.text(5, y_start + component_height/4, 'Layer Norm', 
               ha='center', va='center', fontsize=8)
        
        y_start += layer_spacing
        
        # 레이어 구분선
        if i < num_layers - 1:
            ax.axhline(y=y_start, color='gray', linestyle='--', alpha=0.5)
            y_start += 0.3
    
    # 출력 레이어
    rect = patches.Rectangle((1, y_start), 8, component_height, 
                           linewidth=1, edgecolor='black', facecolor=colors['output'])
    ax.add_patch(rect)
    ax.text(5, y_start + component_height/2, 'Output Projection', 
           ha='center', va='center', fontsize=10, weight='bold')
    
    # 잔차 연결 화살표 그리기
    arrow_props = dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', color='red', alpha=0.7)
    
    # 설정
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, y_start + 1.5)
    ax.set_title(f'Transformer Encoder Architecture\n({num_layers} layers, {num_heads} heads, d_model={d_model})', 
                fontsize=14, weight='bold')
    ax.axis('off')
    
    # 범례
    legend_elements = [
        patches.Patch(color=colors['embedding'], label='Embedding'),
        patches.Patch(color=colors['attention'], label='Multi-Head Attention'),
        patches.Patch(color=colors['feedforward'], label='Feed Forward'),
        patches.Patch(color=colors['norm'], label='Layer Normalization'),
        patches.Patch(color=colors['output'], label='Output')
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    plt.tight_layout()
    plt.show()


def plot_attention_patterns_comparison(patterns_dict, figsize=(15, 10)):
    """
    다양한 어텐션 패턴들을 비교 시각화
    
    Args:
        patterns_dict: {패턴명: 어텐션_가중치} 딕셔너리
        figsize: 피겨 크기
    """
    num_patterns = len(patterns_dict)
    cols = 3
    rows = (num_patterns + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, (pattern_name, attention_weights) in enumerate(patterns_dict.items()):
        row = i // cols
        col = i % cols
        
        im = axes[row, col].imshow(attention_weights, cmap='Blues', aspect='auto')
        axes[row, col].set_title(pattern_name)
        axes[row, col].set_xlabel('Key Position')
        axes[row, col].set_ylabel('Query Position')
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
    
    # 빈 서브플롯 숨기기
    for i in range(num_patterns, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.suptitle('Attention Patterns Comparison', fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_training_metrics(metrics_dict, figsize=(15, 5)):
    """
    훈련 메트릭들을 시각화
    
    Args:
        metrics_dict: {메트릭명: 값_리스트} 딕셔너리
        figsize: 피겨 크기
    """
    num_metrics = len(metrics_dict)
    fig, axes = plt.subplots(1, num_metrics, figsize=figsize)
    
    if num_metrics == 1:
        axes = [axes]
    
    for i, (metric_name, values) in enumerate(metrics_dict.items()):
        axes[i].plot(values)
        axes[i].set_title(metric_name)
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel(metric_name)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 테스트 코드
    print("시각화 도구 테스트")
    
    # 더미 어텐션 가중치 생성
    attention = np.random.rand(5, 5)
    attention = attention / attention.sum(axis=1, keepdims=True)  # 정규화
    
    # 기본 어텐션 시각화 테스트
    tokens = ["Hello", "world", "this", "is", "test"]
    plot_attention_weights(attention, tokens, tokens, "Test Attention")
    
    print("시각화 도구 테스트 완료!")
