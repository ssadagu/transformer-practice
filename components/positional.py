"""
Positional Encoding 구현

이 모듈은 Transformer에서 위치 정보를 인코딩하는 다양한 방법을 구현합니다.
Transformer는 순서가 없는 구조이므로 위치 정보를 별도로 제공해야 합니다.
"""

import torch
import torch.nn as nn
import math
import numpy as np


class PositionalEncoding(nn.Module):
    """
    사인/코사인 기반 Positional Encoding
    
    Original Transformer 논문에서 제안된 방식:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    Args:
        d_model: 모델의 차원
        max_len: 최대 시퀀스 길이
        dropout: 드롭아웃 비율
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        
        # 위치 인코딩 행렬 생성
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # div_term: 10000^(2i/d_model)을 계산하기 위한 항
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        
        # 짝수 인덱스에는 sin, 홀수 인덱스에는 cos 적용
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 배치 차원 추가 및 파라미터로 등록 (학습되지 않음)
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Positional Encoding을 입력에 추가
        
        Args:
            x: 입력 텐서 (seq_len, batch_size, d_model) 또는 (batch_size, seq_len, d_model)
            
        Returns:
            위치 인코딩이 추가된 텐서
        """
        if x.dim() == 3 and x.size(1) > x.size(0):
            # (batch_size, seq_len, d_model) 형태인 경우
            seq_len = x.size(1)
            x = x + self.pe[:seq_len, :, :].transpose(0, 1)
        else:
            # (seq_len, batch_size, d_model) 형태인 경우
            seq_len = x.size(0)
            x = x + self.pe[:seq_len, :]
        
        return self.dropout(x)
    
    def get_encoding(self, max_len=None):
        """
        위치 인코딩 행렬 반환 (시각화용)
        
        Args:
            max_len: 반환할 최대 길이 (None이면 전체)
            
        Returns:
            위치 인코딩 행렬 (max_len, d_model)
        """
        if max_len is None:
            return self.pe.squeeze(1)
        else:
            return self.pe[:max_len].squeeze(1)


class LearnablePositionalEncoding(nn.Module):
    """
    학습 가능한 Positional Encoding
    
    위치별로 학습 가능한 임베딩을 사용하는 방식
    
    Args:
        d_model: 모델의 차원
        max_len: 최대 시퀀스 길이
        dropout: 드롭아웃 비율
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        
        # 학습 가능한 위치 임베딩
        self.pos_embedding = nn.Embedding(max_len, d_model)
        
        # 가중치 초기화
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
    
    def forward(self, x):
        """
        학습 가능한 위치 인코딩을 입력에 추가
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            위치 인코딩이 추가된 텐서
        """
        batch_size, seq_len, d_model = x.size()
        
        # 위치 인덱스 생성
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # 위치 임베딩 획득 및 추가
        pos_encoding = self.pos_embedding(positions)
        x = x + pos_encoding
        
        return self.dropout(x)


class RelativePositionalEncoding(nn.Module):
    """
    상대적 위치 인코딩 (Relative Positional Encoding)
    
    절대 위치 대신 토큰 간의 상대적 거리를 인코딩하는 방식
    
    Args:
        d_model: 모델의 차원
        max_relative_position: 최대 상대 위치
    """
    
    def __init__(self, d_model, max_relative_position=128):
        super(RelativePositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_relative_position = max_relative_position
        
        # 상대 위치 임베딩 (음수와 양수 위치 모두 포함)
        vocab_size = 2 * max_relative_position + 1
        self.relative_position_embeddings = nn.Embedding(vocab_size, d_model)
        
        # 가중치 초기화
        nn.init.normal_(self.relative_position_embeddings.weight, std=0.02)
    
    def get_relative_positions(self, seq_len):
        """
        상대 위치 행렬 생성
        
        Args:
            seq_len: 시퀀스 길이
            
        Returns:
            상대 위치 행렬 (seq_len, seq_len)
        """
        range_vec = torch.arange(seq_len)
        range_mat = range_vec.unsqueeze(0).expand(seq_len, seq_len)
        relative_positions = range_mat - range_mat.transpose(0, 1)
        
        # 범위를 [-max_relative_position, max_relative_position]로 클리핑
        relative_positions = torch.clamp(relative_positions, 
                                       -self.max_relative_position, 
                                       self.max_relative_position)
        
        # 0부터 시작하는 인덱스로 변환
        relative_positions = relative_positions + self.max_relative_position
        
        return relative_positions
    
    def forward(self, seq_len, device=None):
        """
        상대 위치 인코딩 생성
        
        Args:
            seq_len: 시퀀스 길이
            device: 텐서가 위치할 디바이스
            
        Returns:
            상대 위치 인코딩 (seq_len, seq_len, d_model)
        """
        if device is None:
            device = next(self.parameters()).device
        
        relative_positions = self.get_relative_positions(seq_len).to(device)
        relative_position_embeddings = self.relative_position_embeddings(relative_positions)
        
        return relative_position_embeddings


def visualize_positional_encoding(pe_matrix, title="Positional Encoding"):
    """
    Positional Encoding을 시각화하는 함수
    
    Args:
        pe_matrix: 위치 인코딩 행렬 (seq_len, d_model)
        title: 플롯 제목
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(12, 8))
    
    # 히트맵으로 전체 패턴 시각화
    plt.subplot(2, 2, 1)
    sns.heatmap(pe_matrix.T, cmap='RdBu_r', center=0, cbar_kws={'label': 'Value'})
    plt.title('Positional Encoding Heatmap')
    plt.xlabel('Position')
    plt.ylabel('Dimension')
    
    # 처음 몇 개 차원의 패턴
    plt.subplot(2, 2, 2)
    for i in range(min(8, pe_matrix.size(1))):
        plt.plot(pe_matrix[:, i].numpy(), label=f'Dim {i}', alpha=0.7)
    plt.title('First 8 Dimensions')
    plt.xlabel('Position')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 주파수 분석
    plt.subplot(2, 2, 3)
    # 다양한 주파수의 사인파 시각화
    positions = np.arange(pe_matrix.size(0))
    d_model = pe_matrix.size(1)
    
    for i in [0, 2, 4, 6]:  # 짝수 인덱스 (sin)
        if i < d_model:
            div_term = 10000 ** (i / d_model)
            sin_wave = np.sin(positions / div_term)
            plt.plot(sin_wave, label=f'Sin (i={i})', alpha=0.7)
    
    plt.title('Sine Waves for Different Frequencies')
    plt.xlabel('Position')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 위치별 유사도
    plt.subplot(2, 2, 4)
    # 위치 0과 다른 위치들 간의 코사인 유사도
    pos_0 = pe_matrix[0:1, :]  # 첫 번째 위치
    similarities = torch.cosine_similarity(pos_0, pe_matrix, dim=1)
    plt.plot(similarities.numpy())
    plt.title('Cosine Similarity with Position 0')
    plt.xlabel('Position')
    plt.ylabel('Similarity')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def compare_positional_encodings():
    """
    다양한 위치 인코딩 방식 비교
    """
    d_model = 64
    max_len = 100
    
    # 다양한 위치 인코딩 방식
    sin_cos_pe = PositionalEncoding(d_model, max_len)
    learnable_pe = LearnablePositionalEncoding(d_model, max_len)
    
    # 더미 입력
    dummy_input = torch.zeros(1, max_len, d_model)
    
    # 각 방식의 인코딩 결과
    sin_cos_result = sin_cos_pe(dummy_input.clone())
    learnable_result = learnable_pe(dummy_input.clone())
    
    return sin_cos_result, learnable_result


if __name__ == "__main__":
    # 테스트 코드
    print("Positional Encoding 테스트")
    
    d_model = 512
    max_len = 100
    
    # Sin/Cos Positional Encoding 테스트
    pe = PositionalEncoding(d_model, max_len)
    
    # 더미 입력
    x = torch.randn(1, 50, d_model)
    output = pe(x)
    
    print(f"입력 크기: {x.shape}")
    print(f"출력 크기: {output.shape}")
    
    # 위치 인코딩 행렬 확인
    pe_matrix = pe.get_encoding(50)
    print(f"위치 인코딩 행렬 크기: {pe_matrix.shape}")
    
    print("Positional Encoding 테스트 완료!")
