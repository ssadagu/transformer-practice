"""
Multi-Head Attention 구현

이 모듈은 Transformer의 Multi-Head Attention 메커니즘을 구현합니다.
여러 개의 어텐션 헤드를 병렬로 실행하여 다양한 관점에서 정보를 포착합니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention 메커니즘
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
    where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
    
    Args:
        d_model: 모델의 차원
        num_heads: 어텐션 헤드의 개수
        dropout: 드롭아웃 비율
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 각 헤드의 차원
        
        # Query, Key, Value 변환을 위한 선형 레이어들
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # 출력 변환을 위한 선형 레이어
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None, return_attention=False):
        """
        Multi-Head Attention 순전파
        
        Args:
            query: Query 텐서 (batch_size, seq_len_q, d_model)
            key: Key 텐서 (batch_size, seq_len_k, d_model)
            value: Value 텐서 (batch_size, seq_len_v, d_model)
            mask: 어텐션 마스크
            return_attention: 어텐션 가중치 반환 여부
            
        Returns:
            output: 어텐션 출력 (batch_size, seq_len_q, d_model)
            attention_weights: 어텐션 가중치 (return_attention=True일 때)
        """
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)
        
        # 1. Query, Key, Value를 모든 헤드에 대해 한 번에 계산
        Q = self.w_q(query)  # (batch_size, seq_len_q, d_model)
        K = self.w_k(key)    # (batch_size, seq_len_k, d_model)
        V = self.w_v(value)  # (batch_size, seq_len_v, d_model)
        
        # 2. 헤드별로 분할하여 reshape
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        # 결과: (batch_size, num_heads, seq_len, d_k)
        
        # 3. 마스크 처리 (헤드 차원에 맞게 확장)
        if mask is not None:
            mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)
        
        # 4. 각 헤드에 대해 Scaled Dot-Product Attention 수행
        attention_output, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )
        # attention_output: (batch_size, num_heads, seq_len_q, d_k)
        # attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        
        # 5. 헤드들을 연결 (concatenate)
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.d_model
        )
        # 결과: (batch_size, seq_len_q, d_model)
        
        # 6. 최종 선형 변환
        output = self.w_o(attention_output)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def visualize_heads(self, query, key, value, tokens_q=None, tokens_k=None):
        """
        각 어텐션 헤드의 가중치를 시각화
        
        Args:
            query, key, value: 입력 텐서들
            tokens_q, tokens_k: 토큰 리스트들 (시각화용)
            
        Returns:
            all_attention_weights: 모든 헤드의 어텐션 가중치
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(query, key, value, return_attention=True)
        
        # 첫 번째 배치의 가중치만 반환
        attention_np = attention_weights[0].cpu().numpy()  # (num_heads, seq_len_q, seq_len_k)
        
        return attention_np


class MultiHeadSelfAttention(MultiHeadAttention):
    """
    Multi-Head Self-Attention 클래스
    Query, Key, Value가 모두 같은 입력에서 나오는 경우
    """
    
    def forward(self, x, mask=None, return_attention=False):
        """
        Self-Attention에서는 query, key, value가 모두 같은 입력 x
        """
        return super().forward(x, x, x, mask, return_attention)


def compare_single_vs_multi_head():
    """
    Single-Head vs Multi-Head Attention 비교를 위한 함수
    """
    d_model = 64
    seq_len = 8
    batch_size = 1
    
    # 입력 생성
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Single-Head Attention (num_heads=1)
    single_head = MultiHeadAttention(d_model, num_heads=1)
    
    # Multi-Head Attention (num_heads=8)
    multi_head = MultiHeadAttention(d_model, num_heads=8)
    
    with torch.no_grad():
        single_output, single_attention = single_head(x, x, x, return_attention=True)
        multi_output, multi_attention = multi_head(x, x, x, return_attention=True)
    
    print(f"Single-Head Attention 가중치 크기: {single_attention.shape}")
    print(f"Multi-Head Attention 가중치 크기: {multi_attention.shape}")
    
    return single_attention, multi_attention


def attention_head_analysis(attention_weights, head_names=None):
    """
    각 어텐션 헤드의 특성 분석
    
    Args:
        attention_weights: 어텐션 가중치 (num_heads, seq_len, seq_len)
        head_names: 헤드 이름들 (선택적)
    """
    num_heads, seq_len, _ = attention_weights.shape
    
    if head_names is None:
        head_names = [f"Head {i+1}" for i in range(num_heads)]
    
    analysis_results = {}
    
    for i in range(num_heads):
        head_attention = attention_weights[i]
        
        # 1. 어텐션 집중도 (엔트로피)
        entropy = -np.sum(head_attention * np.log(head_attention + 1e-9), axis=-1)
        avg_entropy = np.mean(entropy)
        
        # 2. 대각선 집중도 (자기 자신에 대한 어텐션)
        diagonal_attention = np.mean(np.diag(head_attention))
        
        # 3. 최대 어텐션 값
        max_attention = np.max(head_attention)
        
        # 4. 어텐션 분산
        attention_variance = np.var(head_attention)
        
        analysis_results[head_names[i]] = {
            'entropy': avg_entropy,
            'diagonal_attention': diagonal_attention,
            'max_attention': max_attention,
            'variance': attention_variance
        }
    
    return analysis_results


if __name__ == "__main__":
    # 테스트 코드
    print("Multi-Head Attention 테스트")
    
    # 모델 초기화
    d_model = 512
    num_heads = 8
    multi_head_attention = MultiHeadAttention(d_model, num_heads)
    
    # 더미 입력 생성
    batch_size, seq_len = 2, 10
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 순전파
    output = multi_head_attention(x, x, x)
    print(f"입력 크기: {x.shape}")
    print(f"출력 크기: {output.shape}")
    
    # 어텐션 가중치 확인
    output, attention_weights = multi_head_attention(x, x, x, return_attention=True)
    print(f"어텐션 가중치 크기: {attention_weights.shape}")
    print("Multi-Head Attention 테스트 완료!")
