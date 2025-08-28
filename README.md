# 🎓 Transformer 학습 프로젝트

이 프로젝트는 Transformer 아키텍처를 단계별로 구현하면서 원리를 학습할 수 있도록 구성되었습니다.

## 🌟 특별한 기능: 고등학생도 쉽게!

**🎯 새로 추가된 고등학생 전용 학습 코스:**
- 복잡한 수학 없이 직관적 이해 중심
- 친근한 비유와 실생활 예시
- 단계별 상호작용 프로그램
- 재미있는 퀴즈와 실험

**🚀 빠른 시작**: [`QUICK_START.md`](QUICK_START.md) ← **5분 만에 체험하기!**

**👥 대상별 학습 경로:**
- 🎓 **고등학생**: [`BEGINNER_GUIDE.md`](BEGINNER_GUIDE.md) ← **친근한 설명**
- 👨‍💻 **개발자/대학생**: [`USAGE_GUIDE.md`](USAGE_GUIDE.md) ← **기술적 가이드**
- 📚 **기초 개념**: [`BASIC_CONCEPTS.md`](BASIC_CONCEPTS.md) ← **쉬운 이론**

## 프로젝트 구조

```
Transformer/
├── components/          # Transformer 구성 요소들
│   ├── attention.py     # Self-Attention 메커니즘
│   ├── multi_head.py    # Multi-Head Attention
│   ├── positional.py    # Positional Encoding
│   ├── feedforward.py   # Feed Forward Network
│   ├── encoder.py       # Transformer Encoder
│   └── decoder.py       # Transformer Decoder
├── examples/            # 실습 예제들
│   ├── step1_attention.py     # Attention 메커니즘 이해
│   ├── step2_multihead.py     # Multi-Head Attention 실습
│   ├── step3_encoder.py       # Encoder 블록 실습
│   └── step4_complete.py      # 완전한 Transformer 실습
├── notebooks/           # Jupyter 노트북
│   └── transformer_tutorial.ipynb
└── utils/               # 유틸리티 함수들
    └── visualization.py # 시각화 도구

```

## 설치 방법

```bash
# 1. 기본 패키지 설치
pip install -r requirements.txt

# 2. 한글 폰트 설정 (중요!)
python setup_fonts.py
```

### 🎨 한글 폰트 설정
그래프에서 한글이 □□□로 깨져 나오는 문제를 방지합니다:
- **자동 설정**: `python setup_fonts.py` 실행
- **지원 OS**: macOS, Windows, Linux 모두 지원  
- **설치 가이드**: 시스템별 나눔고딕 설치 방법 안내

## 학습 순서

1. **Step 1**: Self-Attention 메커니즘 이해
2. **Step 2**: Multi-Head Attention 구현
3. **Step 3**: Positional Encoding 이해
4. **Step 4**: Feed Forward Network 구현
5. **Step 5**: Encoder 블록 완성
6. **Step 6**: Decoder 블록 완성
7. **Step 7**: 완전한 Transformer 모델

각 단계마다 시각화와 함께 원리를 이해할 수 있도록 구성되어 있습니다.
