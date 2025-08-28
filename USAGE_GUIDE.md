# Transformer 학습 가이드 사용법

이 가이드는 Transformer 학습 프로젝트의 구성과 사용 방법을 설명합니다.

## 🚀 빠른 시작

### 1. 환경 설정

```bash
cd /Users/geonho/Documents/Transformer
pip install -r requirements.txt
```

### 2. 단계별 학습

각 단계를 순서대로 실행하여 Transformer를 학습하세요:

```bash
# Step 1: Self-Attention 메커니즘
python examples/step1_attention.py

# Step 2: Multi-Head Attention
python examples/step2_multihead.py

# Step 3: Positional Encoding
python examples/step3_positional.py

# 완전한 데모 실행
python examples/complete_transformer_demo.py
```

### 3. Jupyter 노트북 사용

```bash
cd notebooks
jupyter notebook transformer_tutorial.ipynb
```

## 📁 프로젝트 구조

```
Transformer/
├── components/              # Transformer 구성 요소
│   ├── attention.py         # Self-Attention 메커니즘
│   ├── multi_head.py        # Multi-Head Attention
│   ├── positional.py        # Positional Encoding
│   ├── feedforward.py       # Feed Forward Network
│   ├── encoder.py           # Transformer Encoder
│   └── decoder.py           # Transformer Decoder (예정)
├── examples/                # 단계별 실습 예제
│   ├── step1_attention.py   # Self-Attention 학습
│   ├── step2_multihead.py   # Multi-Head Attention 학습
│   ├── step3_positional.py  # Positional Encoding 학습
│   └── complete_transformer_demo.py  # 완전한 데모
├── notebooks/               # Jupyter 노트북
│   └── transformer_tutorial.ipynb
├── utils/                   # 유틸리티
│   └── visualization.py     # 시각화 도구
├── requirements.txt         # 의존성
├── README.md               # 프로젝트 개요
└── USAGE_GUIDE.md          # 이 파일
```

## 📚 학습 과정

### Step 1: Self-Attention 메커니즘

**목표**: Transformer의 핵심인 Self-Attention 이해

**실행**: `python examples/step1_attention.py`

**학습 내용**:
- Query, Key, Value의 개념
- Attention Score 계산 과정
- Softmax를 통한 확률 분포 생성
- 다양한 입력 패턴에서의 어텐션 동작

**주요 시각화**:
- 어텐션 가중치 히트맵
- 스케일링 팩터의 영향
- 벡터 유사성에 따른 어텐션 패턴

### Step 2: Multi-Head Attention

**목표**: 여러 헤드가 다양한 정보를 포착하는 방식 이해

**실행**: `python examples/step2_multihead.py`

**학습 내용**:
- Multi-Head Attention의 구조
- 헤드별 특성 분석
- 헤드 개수에 따른 성능 변화
- 헤드 간 다양성과 상호 보완성

**주요 시각화**:
- 모든 헤드의 어텐션 패턴
- 헤드 간 유사도 분석
- 헤드별 특성 비교

### Step 3: Positional Encoding

**목표**: 위치 정보 인코딩 방법과 중요성 이해

**실행**: `python examples/step3_positional.py`

**학습 내용**:
- Sin/Cos 기반 Positional Encoding
- 다양한 주파수 성분과 의미
- 위치별 유사도와 상대적 관계
- Positional Encoding의 중요성

**주요 시각화**:
- 위치 인코딩 패턴
- 주파수 스펙트럼 분석
- PE 유무에 따른 어텐션 차이

### 완전한 데모

**목표**: 모든 구성 요소를 결합한 완전한 Transformer 체험

**실행**: `python examples/complete_transformer_demo.py`

**포함 내용**:
- 간단한 언어 모델 훈련
- 어텐션 패턴 분석
- 텍스트 생성 데모
- 학습된 표현 분석

## 🔧 구성 요소 상세

### 1. Self-Attention (`components/attention.py`)

```python
from components.attention import SelfAttention

# 모델 생성
attention = SelfAttention(d_model=512)

# 사용 예시
output = attention(x)
output, attention_weights = attention(x, return_attention=True)
```

**주요 기능**:
- 기본 Self-Attention 메커니즘
- 어텐션 가중치 시각화
- 마스킹 지원

### 2. Multi-Head Attention (`components/multi_head.py`)

```python
from components.multi_head import MultiHeadAttention

# 모델 생성
mha = MultiHeadAttention(d_model=512, num_heads=8)

# 사용 예시
output = mha(query, key, value)
output, attention_weights = mha(query, key, value, return_attention=True)
```

**주요 기능**:
- Multi-Head Attention 구현
- 헤드별 어텐션 패턴 분석
- Self-Attention 버전 제공

### 3. Positional Encoding (`components/positional.py`)

```python
from components.positional import PositionalEncoding

# 모델 생성
pe = PositionalEncoding(d_model=512, max_len=5000)

# 사용 예시
x_with_pos = pe(x)
pe_matrix = pe.get_encoding(100)  # 시각화용
```

**주요 기능**:
- Sin/Cos 기반 위치 인코딩
- 학습 가능한 위치 인코딩
- 상대적 위치 인코딩

### 4. Feed Forward Network (`components/feedforward.py`)

```python
from components.feedforward import FeedForward

# 모델 생성
ffn = FeedForward(d_model=512, d_ff=2048)

# 사용 예시
output = ffn(x)
```

**주요 기능**:
- 표준 Feed Forward Network
- GLU 기반 변형
- Convolutional 변형
- Mixture of Experts 구현

### 5. Transformer Encoder (`components/encoder.py`)

```python
from components.encoder import TransformerEncoder

# 모델 생성
encoder = TransformerEncoder(
    vocab_size=10000,
    d_model=512,
    num_heads=8,
    num_layers=6
)

# 사용 예시
output = encoder(input_ids)
output, attention_weights = encoder(input_ids, return_attention=True)
```

**주요 기능**:
- 완전한 Transformer Encoder
- 레이어별 어텐션 분석
- Pre-Norm 변형 지원

## 🎨 시각화 도구

`utils/visualization.py`에서 제공하는 시각화 도구들:

```python
from utils.visualization import (
    plot_attention_weights,
    plot_multi_head_attention,
    plot_positional_encoding,
    plot_transformer_architecture
)

# 어텐션 가중치 시각화
plot_attention_weights(attention_matrix, tokens)

# Multi-Head Attention 시각화
plot_multi_head_attention(multi_head_attention, tokens)

# Positional Encoding 시각화
plot_positional_encoding(pe_matrix)

# 아키텍처 다이어그램
plot_transformer_architecture(d_model=512, num_heads=8, num_layers=6)
```

## 🛠️ 커스터마이징

### 새로운 어텐션 메커니즘 추가

1. `components/` 디렉토리에 새 파일 생성
2. 기존 클래스를 상속하여 구현
3. `examples/` 디렉토리에 테스트 스크립트 추가

### 새로운 시각화 추가

1. `utils/visualization.py`에 함수 추가
2. 기존 예제에서 사용법 참조

### 데이터셋 변경

`complete_transformer_demo.py`의 `create_toy_dataset()` 함수를 수정하여 다른 패턴의 데이터를 생성할 수 있습니다.

## 📖 추가 학습 자료

### 논문
- "Attention Is All You Need" (Vaswani et al., 2017)
- "BERT: Pre-training of Deep Bidirectional Transformers" (Devlin et al., 2018)
- "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)

### 온라인 자료
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Transformer 모델 이해하기](https://www.tensorflow.org/tutorials/text/transformer)
- [Hugging Face Transformers 라이브러리](https://huggingface.co/docs/transformers/)

## 🐛 문제 해결

### 일반적인 문제들

1. **메모리 부족**: `d_model`이나 `seq_len`을 줄여보세요
2. **수렴하지 않는 훈련**: 학습률을 줄이거나 배치 크기를 늘려보세요
3. **시각화 오류**: matplotlib 백엔드 설정을 확인하세요

### 디버깅 팁

- 각 구성 요소의 출력 크기를 확인하세요
- 어텐션 가중치의 합이 1인지 확인하세요
- 그래디언트 소실/폭발 문제가 없는지 확인하세요

## 🔮 다음 단계

1. **Transformer Decoder 구현**
2. **BERT 스타일 모델 구현**
3. **GPT 스타일 모델 구현**
4. **실제 데이터셋으로 실험**
5. **최신 Transformer 변형들 구현**

## 📞 도움이 필요한 경우

- 코드의 주석을 자세히 읽어보세요
- 각 예제 스크립트의 출력을 확인하세요
- 시각화를 통해 모델의 동작을 이해하세요
- 작은 예제부터 시작하여 점진적으로 복잡하게 만들어보세요

Happy Learning! 🎓✨
