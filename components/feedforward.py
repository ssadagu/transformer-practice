"""
Feed Forward Network 구현

이 모듈은 Transformer의 Feed Forward Network를 구현합니다.
각 어텐션 레이어 다음에 오는 position-wise fully connected feed-forward network입니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FeedForward(nn.Module):
    """
    Position-wise Feed Forward Network
    
    FFN(x) = max(0, xW1 + b1)W2 + b2
    
    Args:
        d_model: 모델의 차원
        d_ff: Feed Forward 네트워크의 내부 차원 (보통 4 * d_model)
        dropout: 드롭아웃 비율
        activation: 활성화 함수 ('relu', 'gelu', 'swish')
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1, activation='relu'):
        super(FeedForward, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model  # 기본값: 4배 확장
        
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 두 개의 선형 레이어
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # 드롭아웃
        self.dropout = nn.Dropout(dropout)
        
        # 활성화 함수 설정
        self.activation = self._get_activation(activation)
        
        # 가중치 초기화
        self._init_weights()
    
    def _get_activation(self, activation):
        """활성화 함수 반환"""
        if activation == 'relu':
            return F.relu
        elif activation == 'gelu':
            return F.gelu
        elif activation == 'swish':
            return lambda x: x * torch.sigmoid(x)
        elif activation == 'leaky_relu':
            return F.leaky_relu
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    
    def _init_weights(self):
        """가중치 초기화"""
        # Xavier/Glorot 초기화
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.constant_(self.linear1.bias, 0)
        nn.init.constant_(self.linear2.bias, 0)
    
    def forward(self, x):
        """
        Feed Forward 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            output: 출력 텐서 (batch_size, seq_len, d_model)
        """
        # 첫 번째 선형 변환 + 활성화 함수
        hidden = self.activation(self.linear1(x))
        
        # 드롭아웃 적용
        hidden = self.dropout(hidden)
        
        # 두 번째 선형 변환
        output = self.linear2(hidden)
        
        return output


class GLU(nn.Module):
    """
    Gated Linear Unit (GLU)
    
    GLU 기반의 Feed Forward Network
    GLU(x) = (xW1 + b1) ⊙ σ(xW2 + b2)
    여기서 ⊙는 element-wise multiplication, σ는 sigmoid
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super(GLU, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.d_ff = d_ff
        
        # GLU를 위한 두 개의 선형 변환
        self.linear_gate = nn.Linear(d_model, d_ff)
        self.linear_value = nn.Linear(d_model, d_ff)
        self.linear_output = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """가중치 초기화"""
        for linear in [self.linear_gate, self.linear_value, self.linear_output]:
            nn.init.xavier_uniform_(linear.weight)
            nn.init.constant_(linear.bias, 0)
    
    def forward(self, x):
        """
        GLU 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            output: 출력 텐서 (batch_size, seq_len, d_model)
        """
        # Gate와 Value 계산
        gate = torch.sigmoid(self.linear_gate(x))
        value = self.linear_value(x)
        
        # Gated activation
        hidden = gate * value
        hidden = self.dropout(hidden)
        
        # 출력 변환
        output = self.linear_output(hidden)
        
        return output


class ConvFeedForward(nn.Module):
    """
    Convolutional Feed Forward Network
    
    1D Convolution을 사용한 Feed Forward Network
    각 위치에서 주변 컨텍스트를 고려할 수 있습니다.
    """
    
    def __init__(self, d_model, d_ff=None, kernel_size=3, dropout=0.1):
        super(ConvFeedForward, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.d_ff = d_ff
        self.kernel_size = kernel_size
        
        # 1D Convolutions
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size, padding=padding)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """가중치 초기화"""
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        nn.init.constant_(self.conv1.bias, 0)
        nn.init.constant_(self.conv2.bias, 0)
    
    def forward(self, x):
        """
        Convolutional Feed Forward 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            output: 출력 텐서 (batch_size, seq_len, d_model)
        """
        # (batch_size, seq_len, d_model) -> (batch_size, d_model, seq_len)
        x = x.transpose(1, 2)
        
        # 첫 번째 컨볼루션 + ReLU
        hidden = F.relu(self.conv1(x))
        hidden = self.dropout(hidden)
        
        # 두 번째 컨볼루션
        output = self.conv2(hidden)
        
        # (batch_size, d_model, seq_len) -> (batch_size, seq_len, d_model)
        output = output.transpose(1, 2)
        
        return output


class ExpertMixtureFFN(nn.Module):
    """
    Mixture of Experts Feed Forward Network
    
    여러 개의 전문가(expert) 네트워크 중에서 입력에 따라 선택적으로 사용
    """
    
    def __init__(self, d_model, d_ff=None, num_experts=4, top_k=2, dropout=0.1):
        super(ExpertMixtureFFN, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        
        # 게이팅 네트워크 (어떤 expert를 사용할지 결정)
        self.gate = nn.Linear(d_model, num_experts)
        
        # 여러 개의 expert 네트워크
        self.experts = nn.ModuleList([
            FeedForward(d_model, d_ff, dropout, activation='relu')
            for _ in range(num_experts)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Mixture of Experts 순전파
        
        Args:
            x: 입력 텐서 (batch_size, seq_len, d_model)
            
        Returns:
            output: 출력 텐서 (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape
        
        # 게이팅 점수 계산
        gate_scores = self.gate(x)  # (batch_size, seq_len, num_experts)
        
        # Top-k experts 선택
        top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_scores, dim=-1)
        
        # 모든 expert의 출력 계산
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(x))
        expert_outputs = torch.stack(expert_outputs, dim=-1)  # (batch, seq, d_model, num_experts)
        
        # Top-k experts의 가중 평균
        output = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, :, i]  # (batch_size, seq_len)
            weight = top_k_weights[:, :, i:i+1]  # (batch_size, seq_len, 1)
            
            # 해당 expert의 출력 선택
            selected_output = expert_outputs.gather(-1, expert_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, d_model, -1)).squeeze(-1)
            output += weight * selected_output
        
        return output


def analyze_feedforward_properties(ff_module, input_tensor):
    """
    Feed Forward Network의 특성 분석
    
    Args:
        ff_module: Feed Forward 모듈
        input_tensor: 입력 텐서
        
    Returns:
        analysis_results: 분석 결과 딕셔너리
    """
    with torch.no_grad():
        # 순전파
        output = ff_module(input_tensor)
        
        # 1. 출력 통계
        output_mean = output.mean().item()
        output_std = output.std().item()
        output_min = output.min().item()
        output_max = output.max().item()
        
        # 2. 활성화 패턴 (첫 번째 레이어)
        if hasattr(ff_module, 'linear1'):
            hidden = ff_module.activation(ff_module.linear1(input_tensor))
            activation_sparsity = (hidden == 0).float().mean().item()
        else:
            activation_sparsity = 0.0
        
        # 3. 그래디언트 노름 (역전파를 위해 requires_grad=True 필요)
        if input_tensor.requires_grad:
            loss = output.sum()
            loss.backward(retain_graph=True)
            grad_norm = input_tensor.grad.norm().item()
        else:
            grad_norm = 0.0
        
        analysis_results = {
            'output_mean': output_mean,
            'output_std': output_std,
            'output_range': (output_min, output_max),
            'activation_sparsity': activation_sparsity,
            'gradient_norm': grad_norm
        }
        
        return analysis_results


if __name__ == "__main__":
    # 테스트 코드
    print("Feed Forward Network 테스트")
    
    d_model = 512
    d_ff = 2048
    batch_size = 2
    seq_len = 10
    
    # 다양한 FFN 모듈 테스트
    ffn_types = {
        'Standard FFN': FeedForward(d_model, d_ff),
        'GLU': GLU(d_model, d_ff),
        'Convolutional FFN': ConvFeedForward(d_model, d_ff),
        'Mixture of Experts': ExpertMixtureFFN(d_model, d_ff, num_experts=4)
    }
    
    # 더미 입력
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"입력 크기: {x.shape}")
    print(f"d_model: {d_model}, d_ff: {d_ff}")
    
    for name, ffn in ffn_types.items():
        output = ffn(x)
        print(f"\n{name}:")
        print(f"  출력 크기: {output.shape}")
        print(f"  파라미터 수: {sum(p.numel() for p in ffn.parameters()):,}")
        
        # 특성 분석
        analysis = analyze_feedforward_properties(ffn, x)
        print(f"  출력 평균: {analysis['output_mean']:.4f}")
        print(f"  출력 표준편차: {analysis['output_std']:.4f}")
    
    print("\nFeed Forward Network 테스트 완료!")
