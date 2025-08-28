"""
Self-Attention 메커니즘 구현

이 모듈은 Transformer의 핵심인 Self-Attention을 구현합니다.
Attention의 수학적 원리를 이해하고 시각화할 수 있도록 구성되었습니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class SelfAttention(nn.Module):
    """
    Self-Attention 메커니즘
    
    Attention(Q, K, V) = softmax(QK^T / √d_k)V
    
    Args:
        d_model: 모델의 차원 (임베딩 차원)
        dropout: 드롭아웃 비율
    """
    
    def __init__(self, d_model, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        
        # Query, Key, Value 변환을 위한 선형 레이어
        self.query_linear = nn.Linear(d_model, d_model)
        self.key_linear = nn.Linear(d_model, d_model)
        self.value_linear = nn.Linear(d_model, d_model)
        
        # 출력 변환을 위한 선형 레이어
        self.output_linear = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None, return_attention=False):
        """
        Self-Attention 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            mask: 어텐션 마스크 (선택적)
            return_attention: 어텐션 가중치 반환 여부
            
        Returns:
            output: 어텐션 출력 (batch_size, seq_len, d_model)
            attention_weights: 어텐션 가중치 (return_attention=True일 때)
        """
        batch_size, seq_len, d_model = x.size()
        
        # 1. Query, Key, Value 계산
        Q = self.query_linear(x)  # (batch_size, seq_len, d_model)
        K = self.key_linear(x)    # (batch_size, seq_len, d_model)
        V = self.value_linear(x)  # (batch_size, seq_len, d_model)
        
        # 2. Attention Score 계산: QK^T / √d_k
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_model)
        # (batch_size, seq_len, seq_len)
        
        # 3. 마스킹 적용 (선택적)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # 4. Softmax 적용하여 어텐션 가중치 계산
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 5. Value와 가중합 계산
        output = torch.matmul(attention_weights, V)  # (batch_size, seq_len, d_model)
        
        # 6. 출력 변환
        output = self.output_linear(output)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def visualize_attention(self, x, tokens=None):
        """
        어텐션 가중치를 시각화하기 위한 메서드
        
        Args:
            x: 입력 텐서
            tokens: 토큰 리스트 (시각화용)
            
        Returns:
            attention_weights: 어텐션 가중치 numpy 배열
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(x, return_attention=True)
            
        # 첫 번째 배치의 어텐션 가중치만 반환
        attention_np = attention_weights[0].cpu().numpy()
        
        return attention_np


def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    """
    스케일드 닷 프로덕트 어텐션 함수
    
    이 함수는 어텐션의 핵심 계산을 보여줍니다:
    Attention(Q, K, V) = softmax(QK^T / √d_k)V
    
    Args:
        Q: Query 텐서 (..., seq_len, d_k)
        K: Key 텐서 (..., seq_len, d_k)
        V: Value 텐서 (..., seq_len, d_v)
        mask: 어텐션 마스크
        dropout: 드롭아웃 레이어
        
    Returns:
        output: 어텐션 출력
        attention_weights: 어텐션 가중치
    """
    d_k = Q.size(-1)
    
    # 1. QK^T 계산 및 스케일링
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    # 2. 마스킹 적용
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    
    # 3. Softmax 적용
    attention_weights = F.softmax(scores, dim=-1)
    
    # 4. 드롭아웃 적용
    if dropout is not None:
        attention_weights = dropout(attention_weights)
    
    # 5. Value와 가중합
    output = torch.matmul(attention_weights, V)
    
    return output, attention_weights


def create_padding_mask(seq, pad_token=0):
    """
    패딩 토큰에 대한 마스크 생성
    
    Args:
        seq: 시퀀스 텐서 (batch_size, seq_len)
        pad_token: 패딩 토큰 인덱스
        
    Returns:
        mask: 패딩 마스크 (batch_size, 1, 1, seq_len)
    """
    mask = (seq != pad_token).unsqueeze(1).unsqueeze(2)
    return mask


def create_look_ahead_mask(size):
    """
    룩어헤드 마스크 생성 (디코더용)
    
    Args:
        size: 시퀀스 길이
        
    Returns:
        mask: 룩어헤드 마스크 (size, size)
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    return mask == 0


if __name__ == "__main__":
    # 간단한 테스트
    print("Self-Attention 테스트")
    
    # 모델 초기화
    d_model = 512
    attention = SelfAttention(d_model)
    
    # 더미 입력 생성
    batch_size, seq_len = 2, 10
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 순전파
    output = attention(x)
    print(f"입력 크기: {x.shape}")
    print(f"출력 크기: {output.shape}")
    
    # 어텐션 가중치 확인
    output, attention_weights = attention(x, return_attention=True)
    print(f"어텐션 가중치 크기: {attention_weights.shape}")
    print("Self-Attention 테스트 완료!")
