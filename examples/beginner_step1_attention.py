"""
🎓 고등학생을 위한 Step 1: Attention(어텐션) 이해하기

이 프로그램은 Transformer의 가장 중요한 개념인 "어텐션"을 
고등학생도 쉽게 이해할 수 있도록 간단한 예시와 함께 설명합니다.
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
from components.attention import SelfAttention
from utils.font_setup import setup_korean_font

# 한글 폰트 설정
setup_korean_font()


def explain_attention_concept():
    """
    😊 어텐션이 뭔지 쉽게 설명하기
    """
    print("🎯" + "="*60)
    print("    어텐션(Attention)이 뭔가요?")
    print("🎯" + "="*60)
    
    print("""
📚 교실 상황으로 이해해보기:

선생님: "영희는 어제 도서관에서 수학 공부를 했어요"

🤔 이 문장에서 "공부를 했어요"를 이해하려면 어디에 집중해야 할까요?

👀 중요한 부분들:
   - "영희는" ← 누가 공부했지? (높은 집중도 ⭐⭐⭐)
   - "수학" ← 뭘 공부했지? (높은 집중도 ⭐⭐⭐)
   - "도서관에서" ← 어디서 했지? (중간 집중도 ⭐⭐)
   - "어제" ← 언제 했지? (중간 집중도 ⭐⭐)
   - "는", "을" ← 문법 요소 (낮은 집중도 ⭐)

💡 어텐션 = 컴퓨터가 이런 식으로 "어디에 집중할지" 자동으로 찾는 기술!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def simple_attention_example():
    """
    🔍 정말 간단한 어텐션 예제
    """
    print("\n" + "🔍" + "="*60)
    print("    간단한 어텐션 실험해보기")
    print("🔍" + "="*60)
    
    # 초간단 문장 예제
    sentence = "고양이가 잠을 잔다"
    words = sentence.split()
    
    print(f"📝 예제 문장: '{sentence}'")
    print(f"🔤 단어들: {words}")
    
    print("""
🤖 컴퓨터 생각 과정:
   1. "잠을"이라는 단어를 이해하려고 해
   2. 다른 단어들과 얼마나 관련있는지 점수를 매겨
   3. 관련도가 높은 단어들에 더 집중!
    """)
    
    # 가상의 어텐션 점수 (이해하기 쉽게 만든 예시)
    attention_scores = {
        ("잠을", "고양이가"): 0.8,  # 누가 잠을 자는지 중요!
        ("잠을", "잠을"): 0.9,      # 자기 자신과 가장 관련도 높음
        ("잠을", "잔다"): 0.7,      # 동작과 관련
        ("잠을", "이가"): 0.1       # 문법 요소는 덜 중요
    }
    
    print("📊 어텐션 점수 (0~1, 높을수록 중요):")
    for (word1, word2), score in attention_scores.items():
        stars = "⭐" * int(score * 5)
        print(f"   '{word1}' ← '{word2}': {score:.1f} {stars}")
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def visual_attention_demo():
    """
    🎨 어텐션을 눈으로 보기
    """
    print("\n" + "🎨" + "="*60)
    print("    어텐션을 그림으로 보기")
    print("🎨" + "="*60)
    
    # 간단한 문장으로 실제 어텐션 계산
    d_model = 32  # 작은 크기로 빠르게 계산
    attention_model = SelfAttention(d_model)
    
    # 간단한 3단어 문장 ("나는 학생이다")
    words = ["나는", "학생", "이다"]
    print(f"📝 문장: {' '.join(words)}")
    
    # 단순한 임베딩 생성 (실제로는 더 복잡)
    # 각 단어를 32차원 벡터로 표현
    simple_embeddings = torch.tensor([
        [1.0, 0.0, 0.0] + [0.0] * 29,  # "나는" - 주어 특성
        [0.0, 1.0, 0.0] + [0.0] * 29,  # "학생" - 명사 특성  
        [0.0, 0.0, 1.0] + [0.0] * 29,  # "이다" - 서술어 특성
    ], dtype=torch.float32).unsqueeze(0)  # 배치 차원 추가
    
    print("\n🧠 컴퓨터가 어텐션 계산 중...")
    
    with torch.no_grad():
        output, attention_weights = attention_model(simple_embeddings, return_attention=True)
    
    # 어텐션 가중치 시각화
    attention_matrix = attention_weights[0].numpy()
    
    print("\n📊 어텐션 결과 (숫자가 클수록 더 관련있음):")
    print("-" * 40)
    
    for i, word1 in enumerate(words):
        for j, word2 in enumerate(words):
            score = attention_matrix[i, j]
            stars = "⭐" * max(1, int(score * 5))
            print(f"'{word1}' → '{word2}': {score:.3f} {stars}")
    
    # 시각화
    plt.figure(figsize=(8, 6))
    sns.heatmap(attention_matrix, 
                annot=True, 
                fmt='.3f',
                xticklabels=words, 
                yticklabels=words,
                cmap='Blues',
                cbar_kws={'label': '어텐션 점수'})
    
    plt.title('🎯 어텐션 히트맵\n(진한 파란색 = 더 중요한 관계)', fontsize=14)
    plt.xlabel('어디에서 정보를 가져올까? (Key)', fontsize=12)
    plt.ylabel('누가 정보를 찾고 있을까? (Query)', fontsize=12)
    plt.tight_layout()
    plt.show()
    
    print("""
🎉 축하해요! 방금 실제 어텐션이 작동하는 걸 봤어요!

💡 발견한 것들:
   - 대각선이 진함 = 자기 자신과 가장 관련도 높음
   - "나는"과 "학생" = 주어와 명사의 관계
   - "학생"과 "이다" = 명사와 서술어의 관계
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def attention_intuition_test():
    """
    🧩 어텐션 직감 테스트
    """
    print("\n" + "🧩" + "="*60)
    print("    어텐션 직감 테스트")
    print("🧩" + "="*60)
    
    test_cases = [
        {
            "sentence": "강아지가 공을 물었다",
            "focus_word": "물었다",
            "options": ["강아지가", "공을", "가", "을"],
            "correct": "공을",
            "explanation": "무언가를 '물다'는 행동에서 가장 중요한 건 '무엇을' 무는지예요!"
        },
        {
            "sentence": "어머니께서 맛있는 요리를 하셨다",
            "focus_word": "요리를",
            "options": ["어머니께서", "맛있는", "하셨다", "께서"],
            "correct": "맛있는",
            "explanation": "'요리'라는 명사는 그것을 꾸며주는 형용사 '맛있는'과 가장 관련이 깊어요!"
        }
    ]
    
    score = 0
    
    for i, test in enumerate(test_cases):
        print(f"\n📝 문제 {i+1}: '{test['sentence']}'")
        print(f"🎯 '{test['focus_word']}'라는 단어가 가장 집중해야 할 단어는?")
        
        for j, option in enumerate(test['options']):
            print(f"   {j+1}. {option}")
        
        while True:
            try:
                answer = int(input("\n정답 번호를 입력하세요 (1-4): "))
                if 1 <= answer <= 4:
                    break
                else:
                    print("1-4 사이의 숫자를 입력해주세요!")
            except ValueError:
                print("숫자를 입력해주세요!")
        
        selected = test['options'][answer-1]
        if selected == test['correct']:
            print("🎉 정답! 대단해요!")
            score += 1
        else:
            print(f"😅 아쉬워요. 정답은 '{test['correct']}'입니다.")
        
        print(f"💡 설명: {test['explanation']}")
        print("-" * 50)
    
    print(f"\n🏆 최종 점수: {score}/{len(test_cases)}")
    
    if score == len(test_cases):
        print("🌟 완벽해요! 어텐션의 개념을 정말 잘 이해했네요!")
    elif score >= len(test_cases) // 2:
        print("👍 좋아요! 어텐션의 기본 개념을 이해하고 있어요!")
    else:
        print("💪 괜찮아요! 더 연습하면 분명 잘할 수 있을 거예요!")
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def real_world_examples():
    """
    🌍 실생활 어텐션 예시
    """
    print("\n" + "🌍" + "="*60)
    print("    실생활에서 어텐션 찾기")
    print("🌍" + "="*60)
    
    examples = [
        {
            "title": "📱 스마트폰 번역 앱",
            "description": """
영어: "I love my dog"
한국어: "나는 내 강아지를 사랑해"

🤖 번역 AI의 생각:
- "love" → "사랑해" (동사-동사 관계에 집중)
- "my dog" → "내 강아지를" (소유관계 + 목적어 관계에 집중)
- "I" → "나는" (주어-주어 관계에 집중)
            """
        },
        {
            "title": "🔍 검색 엔진",
            "description": """
검색어: "서울 맛집 추천"

🤖 검색 AI의 생각:
- "서울" ← 지역 정보에 높은 어텐션
- "맛집" ← 핵심 키워드에 높은 어텐션  
- "추천" ← 사용자 의도에 높은 어텐션

결과: 서울의 맛집 리스트 + 리뷰 + 위치정보
            """
        },
        {
            "title": "💬 챗봇 (ChatGPT)",
            "description": """
질문: "수학 숙제가 어려워서 도움이 필요해"

🤖 ChatGPT의 생각:
- "수학" ← 과목에 어텐션
- "숙제" ← 상황에 어텐션
- "어려워서" ← 감정/상태에 어텐션
- "도움이 필요해" ← 요청사항에 높은 어텐션

답변: 구체적인 수학 도움 제공
            """
        }
    ]
    
    for i, example in enumerate(examples):
        print(f"\n{example['title']}")
        print(example['description'])
        if i < len(examples) - 1:
            input("📖 다음 예시를 보려면 Enter를 눌러주세요...")
    
    print("""
🎯 공통점 발견했나요?

모든 AI가 하는 일:
1. 입력에서 중요한 부분 찾기 (어텐션!)
2. 관련된 정보들 연결하기
3. 맥락에 맞는 결과 만들기

바로 이게 어텐션의 힘이에요! 🚀
    """)


def main():
    """
    🎓 메인 학습 프로그램
    """
    print("🎓" + "="*60)
    print("  고등학생을 위한 어텐션(Attention) 완전 정복!")
    print("🎓" + "="*60)
    
    print("""
🌟 오늘 배울 내용:
   1. 어텐션이 뭔지 쉽게 이해하기
   2. 간단한 예제로 실험해보기  
   3. 실제 어텐션 시각화 보기
   4. 직감 테스트로 실력 확인하기
   5. 실생활 어텐션 예시 알아보기

⏰ 예상 시간: 약 15-20분
💪 준비됐나요? 시작해볼까요!
    """)
    
    input("🚀 시작하려면 Enter를 눌러주세요...")
    
    try:
        # 1. 개념 설명
        explain_attention_concept()
        
        # 2. 간단한 예제
        simple_attention_example()
        
        # 3. 시각화 데모
        visual_attention_demo()
        
        # 4. 직감 테스트
        attention_intuition_test()
        
        # 5. 실생활 예시
        real_world_examples()
        
        # 마무리
        print("\n" + "🎉" + "="*60)
        print("    Step 1 완료! 정말 수고했어요!")
        print("🎉" + "="*60)
        
        print("""
🏆 오늘 배운 것들:
   ✅ 어텐션 = 컴퓨터가 중요한 부분에 집중하는 기술
   ✅ 단어들 사이의 관계를 자동으로 찾아냄
   ✅ 번역, 검색, 챗봇 등 모든 곳에서 사용됨
   ✅ 히트맵으로 어텐션 패턴을 볼 수 있음

🎯 다음 단계 예고:
   Step 2에서는 "Multi-Head Attention"을 배워볼 거예요!
   여러 개의 관점에서 동시에 문장을 분석하는 방법이에요.
   
   더 궁금하다면:
   python examples/beginner_step2_multihead.py
        """)
        
    except KeyboardInterrupt:
        print("\n\n👋 언제든 다시 돌아와서 계속 배워보세요!")
    except Exception as e:
        print(f"\n😅 오류가 발생했어요: {e}")
        print("프로그램을 다시 실행해보세요!")


if __name__ == "__main__":
    main()
