"""
Transformer Encoder 구현

이 모듈은 Transformer의 Encoder 블록과 전체 Encoder를 구현합니다.
각 Encoder 블록은 Multi-Head Attention과 Feed Forward Network로 구성되며,
잔차 연결(residual connection)과 층 정규화(layer normalization)를 포함합니다.
"""

import torch
import torch.nn as nn
import math
import copy
from .multi_head import MultiHeadSelfAttention
from .feedforward import FeedForward
from .positional import PositionalEncoding


class LayerNorm(nn.Module):
    """
    Layer Normalization
    
    각 샘플의 feature 차원에 대해 정규화를 수행합니다.
    
    Args:
        d_model: 모델의 차원
        eps: 수치 안정성을 위한 작은 값
    """
    
    def __init__(self, d_model, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.d_model = d_model
        self.eps = eps
        
        # 학습 가능한 파라미터
        self.gamma = nn.Parameter(torch.ones(d_model))  # Scale parameter
        self.beta = nn.Parameter(torch.zeros(d_model))  # Shift parameter
    
    def forward(self, x):
        """
        Layer Normalization 적용
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            정규화된 텐서
        """
        # 마지막 차원에 대해 평균과 분산 계산
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        
        # 정규화 및 스케일링
        normalized = (x - mean) / (std + self.eps)
        output = self.gamma * normalized + self.beta
        
        return output


class EncoderBlock(nn.Module):
    """
    단일 Transformer Encoder 블록
    
    구조:
    1. Multi-Head Self-Attention
    2. Add & Norm (잔차 연결 + 층 정규화)
    3. Feed Forward Network
    4. Add & Norm (잔차 연결 + 층 정규화)
    
    Args:
        d_model: 모델의 차원
        num_heads: 어텐션 헤드 수
        d_ff: Feed Forward 네트워크의 내부 차원
        dropout: 드롭아웃 비율
        activation: Feed Forward의 활성화 함수
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        super(EncoderBlock, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Multi-Head Self-Attention
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        
        # Feed Forward Network
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        # Layer Normalizations
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        
        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, return_attention=False):
        """
        Encoder Block 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            mask: 어텐션 마스크 (선택적)
            return_attention: 어텐션 가중치 반환 여부
            
        Returns:
            output: 출력 텐서 (batch_size, seq_len, d_model)
            attention_weights: 어텐션 가중치 (return_attention=True일 때)
        """
        # 1. Multi-Head Self-Attention + Residual + Layer Norm
        if return_attention:
            attn_output, attention_weights = self.self_attention(x, mask, return_attention=True)
        else:
            attn_output = self.self_attention(x, mask)
            attention_weights = None
        
        x = self.norm1(x + self.dropout(attn_output))
        
        # 2. Feed Forward + Residual + Layer Norm
        ff_output = self.feed_forward(x)
        output = self.norm2(x + self.dropout(ff_output))
        
        if return_attention:
            return output, attention_weights
        return output


class TransformerEncoder(nn.Module):
    """
    완전한 Transformer Encoder
    
    여러 개의 EncoderBlock을 스택으로 쌓은 구조
    
    Args:
        vocab_size: 어휘 크기
        d_model: 모델의 차원
        num_heads: 어텐션 헤드 수
        num_layers: Encoder 블록의 수
        d_ff: Feed Forward 네트워크의 내부 차원
        max_seq_len: 최대 시퀀스 길이
        dropout: 드롭아웃 비율
        activation: Feed Forward의 활성화 함수
    """
    
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, 
                 d_ff=None, max_seq_len=5000, dropout=0.1, activation='relu'):
        super(TransformerEncoder, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # 입력 임베딩
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional Encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Encoder 블록들
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        # 최종 Layer Normalization
        self.final_norm = LayerNorm(d_model)
        
        # 임베딩 스케일링 팩터
        self.embedding_scale = math.sqrt(d_model)
        
        # 가중치 초기화
        self._init_weights()
    
    def _init_weights(self):
        """가중치 초기화"""
        # 임베딩 초기화
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
    
    def create_padding_mask(self, seq, pad_token=0):
        """
        패딩 토큰에 대한 마스크 생성
        
        Args:
            seq: 입력 시퀀스 (batch_size, seq_len)
            pad_token: 패딩 토큰 인덱스
            
        Returns:
            mask: 패딩 마스크 (batch_size, 1, 1, seq_len)
        """
        mask = (seq != pad_token).unsqueeze(1).unsqueeze(2)
        return mask
    
    def forward(self, src, src_mask=None, return_attention=False):
        """
        Transformer Encoder 순전파
        
        Args:
            src: 소스 시퀀스 (batch_size, seq_len)
            src_mask: 소스 마스크 (선택적)
            return_attention: 모든 레이어의 어텐션 가중치 반환 여부
            
        Returns:
            output: 인코더 출력 (batch_size, seq_len, d_model)
            attention_weights: 각 레이어의 어텐션 가중치 리스트 (return_attention=True일 때)
        """
        # 1. 임베딩 + 스케일링
        x = self.embedding(src) * self.embedding_scale
        
        # 2. Positional Encoding 추가
        x = self.positional_encoding(x)
        
        # 3. 패딩 마스크 생성 (제공되지 않은 경우)
        if src_mask is None:
            src_mask = self.create_padding_mask(src)
        
        # 4. 모든 Encoder 블록 통과
        all_attention_weights = []
        
        for encoder_block in self.encoder_blocks:
            if return_attention:
                x, attention_weights = encoder_block(x, src_mask, return_attention=True)
                all_attention_weights.append(attention_weights)
            else:
                x = encoder_block(x, src_mask)
        
        # 5. 최종 Layer Normalization
        output = self.final_norm(x)
        
        if return_attention:
            return output, all_attention_weights
        return output


class PreNormEncoderBlock(nn.Module):
    """
    Pre-Layer Normalization Encoder Block
    
    최근 연구에서 제안된 구조로, Layer Norm을 먼저 적용하는 방식
    
    구조:
    1. Layer Norm -> Multi-Head Self-Attention -> Add
    2. Layer Norm -> Feed Forward -> Add
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        super(PreNormEncoderBlock, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        # Components
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        # Pre-normalization layers
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, return_attention=False):
        """Pre-Norm Encoder Block 순전파"""
        # 1. Layer Norm -> Self-Attention -> Add
        normed_x = self.norm1(x)
        if return_attention:
            attn_output, attention_weights = self.self_attention(normed_x, mask, return_attention=True)
        else:
            attn_output = self.self_attention(normed_x, mask)
            attention_weights = None
        
        x = x + self.dropout(attn_output)
        
        # 2. Layer Norm -> Feed Forward -> Add
        normed_x = self.norm2(x)
        ff_output = self.feed_forward(normed_x)
        output = x + self.dropout(ff_output)
        
        if return_attention:
            return output, attention_weights
        return output


def analyze_encoder_layer_outputs(encoder, input_ids, layer_indices=None):
    """
    Encoder의 각 레이어 출력을 분석하는 함수
    
    Args:
        encoder: TransformerEncoder 모델
        input_ids: 입력 토큰 ID (batch_size, seq_len)
        layer_indices: 분석할 레이어 인덱스 (None이면 모든 레이어)
        
    Returns:
        layer_outputs: 각 레이어의 출력 텐서 리스트
        statistics: 각 레이어의 통계 정보
    """
    if layer_indices is None:
        layer_indices = list(range(len(encoder.encoder_blocks)))
    
    # 임베딩 + Positional Encoding
    x = encoder.embedding(input_ids) * encoder.embedding_scale
    x = encoder.positional_encoding(x)
    
    layer_outputs = [x]  # 임베딩 출력 포함
    statistics = []
    
    # 각 레이어 통과하면서 분석
    with torch.no_grad():
        for i, encoder_block in enumerate(encoder.encoder_blocks):
            x = encoder_block(x)
            layer_outputs.append(x)
            
            # 통계 계산
            stats = {
                'layer': i,
                'mean': x.mean().item(),
                'std': x.std().item(),
                'min': x.min().item(),
                'max': x.max().item(),
                'norm': x.norm().item()
            }
            statistics.append(stats)
    
    return layer_outputs, statistics


def compute_encoder_attention_rollout(attention_weights):
    """
    Attention Rollout 계산
    
    여러 레이어의 어텐션을 결합하여 토큰 간의 전체적인 관계를 분석
    
    Args:
        attention_weights: 각 레이어의 어텐션 가중치 리스트
        
    Returns:
        rollout: Attention rollout 행렬
    """
    # 모든 헤드의 평균 어텐션 계산
    layer_attentions = []
    for layer_attention in attention_weights:
        # (batch, num_heads, seq_len, seq_len) -> (batch, seq_len, seq_len)
        avg_attention = layer_attention.mean(dim=1)
        layer_attentions.append(avg_attention)
    
    # Attention rollout 계산
    batch_size, seq_len, _ = layer_attentions[0].shape
    rollout = torch.eye(seq_len).unsqueeze(0).expand(batch_size, -1, -1)
    
    for attention in layer_attentions:
        # 잔차 연결 고려
        attention_with_residual = 0.5 * attention + 0.5 * torch.eye(seq_len).unsqueeze(0)
        rollout = torch.matmul(attention_with_residual, rollout)
    
    return rollout


if __name__ == "__main__":
    # 테스트 코드
    print("Transformer Encoder 테스트")
    
    # 모델 파라미터
    vocab_size = 10000
    d_model = 512
    num_heads = 8
    num_layers = 6
    seq_len = 20
    batch_size = 2
    
    # 모델 생성
    encoder = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )
    
    # 더미 입력
    src = torch.randint(1, vocab_size, (batch_size, seq_len))
    
    print(f"입력 크기: {src.shape}")
    print(f"모델 파라미터 수: {sum(p.numel() for p in encoder.parameters()):,}")
    
    # 순전파
    output = encoder(src)
    print(f"출력 크기: {output.shape}")
    
    # 어텐션 가중치 포함 순전파
    output, attention_weights = encoder(src, return_attention=True)
    print(f"어텐션 가중치 개수 (레이어별): {len(attention_weights)}")
    print(f"각 레이어 어텐션 가중치 크기: {attention_weights[0].shape}")
    
    # 단일 Encoder 블록 테스트
    print("\n단일 Encoder 블록 테스트:")
    encoder_block = EncoderBlock(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    block_output = encoder_block(x)
    print(f"블록 출력 크기: {block_output.shape}")
    
    print("Transformer Encoder 테스트 완료!")
