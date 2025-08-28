# 🚀 5분 만에 시작하기

바쁜 분들을 위한 초고속 시작 가이드입니다!

## 🎯 나는 누구인가요?

### 🎓 고등학생이에요
```bash
# 1단계: 기초 개념 읽기 (5분)
cat BASIC_CONCEPTS.md

# 2단계: 첫 번째 체험 (10분)  
python examples/beginner_step1_attention.py

# 3단계: 완전한 체험 (20분)
python examples/beginner_complete_demo.py
```
**📖 자세한 가이드**: [`BEGINNER_GUIDE.md`](BEGINNER_GUIDE.md)

### 👨‍💻 개발자/대학생이에요
```bash
# 1단계: 프로젝트 구조 파악
python examples/step1_attention.py

# 2단계: 완전한 데모 실행
python examples/complete_transformer_demo.py

# 3단계: Jupyter 노트북
jupyter notebook notebooks/transformer_tutorial.ipynb
```
**📖 자세한 가이드**: [`USAGE_GUIDE.md`](USAGE_GUIDE.md)

### 🧑‍🏫 교육자이에요
```bash
# 학생들과 함께 실행하기 좋은 순서:

# 1. 개념 설명 (10분)
python examples/beginner_step1_attention.py

# 2. 상호작용 (15분)  
python examples/beginner_step2_multihead.py

# 3. 종합 체험 (20분)
python examples/beginner_complete_demo.py
```

## ⚡ 초고속 설치

```bash
# 필수 패키지만 빠르게 설치
pip install torch matplotlib seaborn numpy

# 프로젝트 폴더로 이동
cd /Users/geonho/Documents/Transformer

# 🎨 한글 폰트 설정 (중요!)
python setup_fonts.py

# 바로 시작!
python examples/beginner_step1_attention.py
```

### 🎨 한글 폰트 설정이 중요한 이유
- 그래프의 한글 라벨이 □□□로 깨져서 나올 수 있어요
- `setup_fonts.py`를 먼저 실행하면 자동으로 해결됩니다!
- 맥, 윈도우, 리눅스 모두 지원

## 🎯 30초 맛보기

```python
# 간단한 어텐션 체험
import torch
from components.attention import SelfAttention

# AI 모델 생성
attention = SelfAttention(64)

# 문장 처리 (숫자는 단어를 나타냄)
sentence = torch.randn(1, 5, 64)  # "나는 학교에 간다"
output, weights = attention(sentence, return_attention=True)

print(f"입력: {sentence.shape}")
print(f"출력: {output.shape}")  
print(f"어텐션: {weights.shape}")
print("🎉 성공! AI가 문장을 이해했어요!")
```

## 📝 체크리스트

### ✅ 설치 확인
- [ ] Python 3.7+ 설치됨
- [ ] PyTorch 설치됨  
- [ ] Matplotlib 설치됨
- [ ] 프로젝트 폴더에 있음

### ✅ 첫 실행
- [ ] `beginner_step1_attention.py` 실행됨
- [ ] 그래프가 나타남
- [ ] 상호작용 가능

### ✅ 이해도 체크
- [ ] Attention이 뭔지 알겠음
- [ ] 어텐션 히트맵을 볼 수 있음
- [ ] 다음 단계가 기대됨

## 🆘 문제 해결

### 자주 발생하는 문제들

**🚨 ModuleNotFoundError: No module named 'torch'**
```bash
pip install torch
```

**🚨 파일을 찾을 수 없음**
```bash
# 올바른 폴더에 있는지 확인
pwd
# /Users/geonho/Documents/Transformer 여야 함
```

**🚨 그래프가 안 나옴**
```bash
# matplotlib 백엔드 설정
export MPLBACKEND=TkAgg
```

**🚨 한글이 □□□로 나옴**
```bash
# 한글 폰트 설정 스크립트 실행
python setup_fonts.py

# 또는 수동으로 나눔고딕 설치 후 Python 재시작
```

**🚨 프로그램이 멈춤**
- Ctrl+C로 중단하고 다시 실행
- 터미널을 새로 열어서 시도

## 🎊 다음 단계

### 🎓 고등학생 경로
1. ✅ Quick Start (지금 여기!)
2. 📚 [기초 개념](BASIC_CONCEPTS.md) 읽기
3. 🎮 [단계별 학습](BEGINNER_GUIDE.md) 시작

### 👨‍💻 개발자 경로  
1. ✅ Quick Start (지금 여기!)
2. 🔧 [사용법 가이드](USAGE_GUIDE.md) 확인
3. 💻 코드 직접 수정해보기

## 🌟 첫 성공을 축하해요!

프로그램이 실행되었다면 여러분은 이미:
- ✨ 실제 AI 코드를 실행해봤어요
- 🧠 Transformer의 첫 번째 구성 요소를 체험했어요  
- 🚀 AI 개발의 첫 걸음을 내딛었어요

**이제 본격적인 여행을 시작해보세요!** 🎉

---

**⏰ 소요시간**: 
- 설치: 2분
- 첫 실행: 3분  
- 기본 이해: 10분
- **총합: 15분이면 충분!**
