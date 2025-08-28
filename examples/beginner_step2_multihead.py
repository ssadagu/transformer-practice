"""
🎓 고등학생을 위한 Step 2: Multi-Head Attention 이해하기

여러 개의 "관점"에서 동시에 문장을 분석하는 방법을 배워봅시다!
마치 여러 명의 친구들이 각자 다른 관점에서 같은 문제를 보는 것과 같아요.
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
from components.multi_head import MultiHeadAttention
from utils.font_setup import setup_korean_font

# 한글 폰트 설정
setup_korean_font()


def explain_multihead_concept():
    """
    🎭 Multi-Head Attention이 뭔지 쉽게 설명하기
    """
    print("🎭" + "="*60)
    print("    Multi-Head Attention이 뭔가요?")
    print("🎭" + "="*60)
    
    print("""
🏫 학급 회의 상황으로 이해해보기:

문제: "우리 반 소풍을 어디로 갈까?"

🤔 한 명이 혼자 결정한다면?
   - 놓치는 부분이 많을 수 있어요
   - 편향된 판단을 할 수 있어요

👥 여러 명이 각자 다른 관점에서 본다면?

🎨 예술부장 관점: "경치가 아름다운 곳이 좋겠어"
💰 총무부장 관점: "비용이 적게 드는 곳이 좋겠어"  
🏃 체육부장 관점: "신체활동을 할 수 있는 곳이 좋겠어"
🍕 급식부장 관점: "맛있는 음식이 있는 곳이 좋겠어"

➡️ 모든 의견을 종합하면 최고의 결정!

💡 Multi-Head Attention = 여러 관점에서 동시에 분석하는 기술!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def simple_multihead_analogy():
    """
    🔍 간단한 Multi-Head 비유
    """
    print("\n" + "🔍" + "="*60)
    print("    영화 리뷰로 이해하는 Multi-Head")
    print("🔍" + "="*60)
    
    print("""
🎬 영화: "아바타: 물의 길"

각자 다른 관점으로 리뷰하기:

👁️ Head 1 (스토리 전문가):
   "스토리가 탄탄하고 감동적이야!"
   → 줄거리, 캐릭터 발전에 집중 ⭐⭐⭐⭐⭐

🎨 Head 2 (영상미 전문가):  
   "CGI와 영상미가 환상적이야!"
   → 시각 효과, 색감에 집중 ⭐⭐⭐⭐⭐

🎵 Head 3 (음악 전문가):
   "음악과 효과음이 완벽해!"
   → 사운드트랙, 음향에 집중 ⭐⭐⭐⭐

🎭 Head 4 (연기 전문가):
   "배우들의 연기가 자연스러워!"
   → 연기력, 캐스팅에 집중 ⭐⭐⭐

📊 최종 종합 리뷰: 모든 관점을 합쳐서 완전한 평가!
    """)
    
    print("""
🧠 컴퓨터도 똑같이 작동해요:

문장: "고양이가 창가에서 햇볕을 쬐며 잠을 잔다"

👁️ Head 1: 주어-동사 관계에 집중
   "고양이가" ↔ "잠을 잔다"

📍 Head 2: 위치 정보에 집중  
   "창가에서" ↔ "잠을 잔다"

☀️ Head 3: 상황 정보에 집중
   "햇볕을 쬐며" ↔ "잠을 잔다"

🔄 Head 4: 연속 동작에 집중
   "쬐며" ↔ "잔다" (동시에 일어나는 행동)
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def visual_multihead_demo():
    """
    🎨 Multi-Head Attention을 눈으로 보기
    """
    print("\n" + "🎨" + "="*60)
    print("    여러 관점을 그림으로 보기")
    print("🎨" + "="*60)
    
    # 4개의 헤드로 간단하게 실험
    d_model = 32
    num_heads = 4
    multi_head_attention = MultiHeadAttention(d_model, num_heads)
    
    # 간단한 4단어 문장
    words = ["강아지가", "공원에서", "신나게", "뛴다"]
    print(f"📝 문장: {' '.join(words)}")
    
    # 의미가 있는 간단한 임베딩 생성
    embeddings = torch.tensor([
        [1.0, 0.0, 0.0, 0.0] + [0.0] * 28,  # "강아지가" - 주어
        [0.0, 1.0, 0.0, 0.0] + [0.0] * 28,  # "공원에서" - 장소  
        [0.0, 0.0, 1.0, 0.0] + [0.0] * 28,  # "신나게" - 상태
        [0.0, 0.0, 0.0, 1.0] + [0.0] * 28,  # "뛴다" - 동사
    ], dtype=torch.float32).unsqueeze(0)
    
    print(f"\n🧠 {num_heads}개의 관점에서 동시에 분석 중...")
    
    with torch.no_grad():
        output, attention_weights = multi_head_attention(
            embeddings, embeddings, embeddings, return_attention=True
        )
    
    # 각 헤드별로 어떤 패턴을 찾았는지 보기
    head_names = ["관계 탐지기", "위치 탐지기", "감정 탐지기", "동작 탐지기"]
    
    attention_matrix = attention_weights[0].numpy()  # 첫 번째 배치
    
    print(f"\n📊 {num_heads}개 헤드의 발견 결과:")
    print("-" * 50)
    
    for head_idx in range(num_heads):
        print(f"\n👁️ {head_names[head_idx]} (Head {head_idx + 1}):")
        head_attention = attention_matrix[head_idx]
        
        # 각 헤드에서 가장 높은 어텐션을 받는 관계 찾기
        max_attention = 0
        best_pair = None
        
        for i in range(len(words)):
            for j in range(len(words)):
                if i != j and head_attention[i, j] > max_attention:
                    max_attention = head_attention[i, j]
                    best_pair = (words[i], words[j])
        
        if best_pair:
            stars = "⭐" * max(1, int(max_attention * 5))
            print(f"   🔍 주목: '{best_pair[0]}' ↔ '{best_pair[1]}' ({max_attention:.3f}) {stars}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for head_idx in range(num_heads):
        im = axes[head_idx].imshow(attention_matrix[head_idx], cmap='Blues')
        axes[head_idx].set_title(f'{head_names[head_idx]}\n(Head {head_idx + 1})', fontsize=12)
        axes[head_idx].set_xticks(range(len(words)))
        axes[head_idx].set_yticks(range(len(words)))
        axes[head_idx].set_xticklabels(words, rotation=45, ha='right')
        axes[head_idx].set_yticklabels(words)
        
        # 각 셀에 값 표시
        for i in range(len(words)):
            for j in range(len(words)):
                text = axes[head_idx].text(j, i, f'{attention_matrix[head_idx, i, j]:.2f}',
                                         ha="center", va="center", color="black" if attention_matrix[head_idx, i, j] < 0.5 else "white")
        
        plt.colorbar(im, ax=axes[head_idx], fraction=0.046, pad=0.04)
    
    plt.suptitle('🎭 4개 관점에서 본 어텐션 패턴\n(진한 파란색 = 강한 관계)', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("""
🎉 대박! 각 헤드가 정말 다른 패턴을 찾았어요!

💡 발견한 것들:
   - 각 헤드마다 집중하는 부분이 달라요
   - 어떤 헤드는 주어-동사 관계를 중요하게 봐요
   - 어떤 헤드는 장소-동작 관계를 중요하게 봐요
   - 모든 정보를 합치면 문장을 완전히 이해할 수 있어요!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def multihead_experiment():
    """
    🧪 Multi-Head 실험실
    """
    print("\n" + "🧪" + "="*60)
    print("    Multi-Head 실험실")
    print("🧪" + "="*60)
    
    print("""
🔬 실험: 헤드 개수를 바꿔가며 비교해보기!

같은 문장을 다른 개수의 헤드로 분석하면 어떻게 될까요?
    """)
    
    sentence = "학생이 도서관에서 열심히 공부한다"
    words = sentence.split()
    print(f"📝 실험 문장: '{sentence}'")
    
    # 헤드 개수별로 실험
    head_counts = [1, 2, 4, 8]
    d_model = 32
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, num_heads in enumerate(head_counts):
        print(f"\n🔍 {num_heads}개 헤드로 실험 중...")
        
        # 모델 생성
        mha = MultiHeadAttention(d_model, num_heads)
        
        # 간단한 임베딩
        embeddings = torch.randn(1, len(words), d_model)
        
        with torch.no_grad():
            _, attention_weights = mha(embeddings, embeddings, embeddings, return_attention=True)
        
        # 모든 헤드의 평균 어텐션
        avg_attention = attention_weights[0].mean(dim=0).numpy()
        
        # 시각화
        im = axes[idx].imshow(avg_attention, cmap='Blues')
        axes[idx].set_title(f'{num_heads}개 헤드\n(평균 어텐션)', fontsize=12)
        axes[idx].set_xticks(range(len(words)))
        axes[idx].set_yticks(range(len(words)))
        axes[idx].set_xticklabels(words, rotation=45, ha='right', fontsize=10)
        axes[idx].set_yticklabels(words, fontsize=10)
        
        plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        
        # 간단한 분석
        diagonal_avg = np.mean(np.diag(avg_attention))
        print(f"   자기 자신 집중도: {diagonal_avg:.3f}")
    
    plt.suptitle('🔢 헤드 개수에 따른 어텐션 변화', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("""
📊 실험 결과 해석:

🤔 헤드가 1개일 때:
   - 한 가지 관점만으로 분석
   - 놓치는 정보가 있을 수 있어요

😊 헤드가 여러 개일 때:  
   - 다양한 관점에서 분석
   - 더 풍부한 정보를 얻을 수 있어요
   - 하지만 너무 많으면 복잡해질 수도...

🎯 적절한 균형이 중요해요!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def multihead_quiz():
    """
    🧩 Multi-Head Attention 퀴즈
    """
    print("\n" + "🧩" + "="*60)
    print("    Multi-Head Attention 퀴즈")
    print("🧩" + "="*60)
    
    questions = [
        {
            "question": "Multi-Head Attention에서 'Head'가 많으면 어떤 장점이 있을까요?",
            "options": [
                "계산이 빨라져요",
                "다양한 관점에서 분석할 수 있어요", 
                "메모리를 적게 써요",
                "더 간단해져요"
            ],
            "correct": 1,
            "explanation": "각 헤드가 서로 다른 관점에서 문장을 분석하므로 더 풍부한 정보를 얻을 수 있어요!"
        },
        {
            "question": "영화 리뷰 예시에서, 음악 전문가 헤드는 주로 무엇에 집중할까요?",
            "options": [
                "배우의 연기력",
                "스토리 전개",
                "사운드트랙과 음향 효과",
                "촬영 기법"
            ],
            "correct": 2,
            "explanation": "음악 전문가는 당연히 영화의 음악과 사운드 관련 요소들에 집중하겠죠!"
        },
        {
            "question": "'강아지가 공원에서 뛰어놀았다'에서 위치 관계에 집중하는 헤드는 어떤 단어들을 중요하게 볼까요?",
            "options": [
                "강아지가 ↔ 뛰어놀았다",
                "공원에서 ↔ 뛰어놀았다",
                "강아지가 ↔ 공원에서", 
                "모든 단어를 똑같이"
            ],
            "correct": 1,
            "explanation": "위치 관계에 집중하는 헤드는 '어디서' 동작이 일어났는지에 주목해요!"
        }
    ]
    
    score = 0
    
    for i, q in enumerate(questions):
        print(f"\n❓ 문제 {i+1}: {q['question']}")
        
        for j, option in enumerate(q['options']):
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
        
        if answer - 1 == q['correct']:
            print("🎉 정답! 훌륭해요!")
            score += 1
        else:
            print(f"😅 아쉬워요. 정답은 '{q['options'][q['correct']]}'입니다.")
        
        print(f"💡 해설: {q['explanation']}")
        print("-" * 50)
    
    print(f"\n🏆 최종 점수: {score}/{len(questions)}")
    
    if score == len(questions):
        print("🌟 완벽해요! Multi-Head Attention 마스터예요!")
    elif score >= len(questions) // 2:
        print("👍 잘했어요! 개념을 잘 이해하고 있어요!")
    else:
        print("💪 조금 더 연습하면 금방 늘 거예요!")
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def practical_applications():
    """
    🌍 실생활 Multi-Head 활용 예시
    """
    print("\n" + "🌍" + "="*60)
    print("    실생활에서 Multi-Head 찾기")
    print("🌍" + "="*60)
    
    applications = [
        {
            "title": "🎬 넷플릭스 추천 시스템",
            "description": """
사용자: "로맨스 영화 추천해줘"

🎭 Multiple Heads 분석:
👁️ 장르 Head: "로맨스" → 로맨스 영화 목록
👁️ 평점 Head: 높은 평점의 영화들 필터링  
👁️ 개인 취향 Head: 사용자 시청 이력 분석
👁️ 트렌드 Head: 최근 인기 영화들 고려

🎯 결과: 개인 맞춤형 로맨스 영화 추천!
            """,
            "lesson": "여러 기준을 동시에 고려해서 더 정확한 추천!"
        },
        {
            "title": "🏥 의료 AI 진단",
            "description": """
환자 증상: "열이 나고 기침이 심해요"

🎭 Multiple Heads 분석:
👁️ 증상 Head: "열" + "기침" 패턴 분석
👁️ 시기 Head: 계절, 유행병 정보 고려
👁️ 병력 Head: 환자 과거 질병 이력 확인  
👁️ 연령 Head: 나이대별 일반적 질병 고려

🎯 결과: 종합적이고 정확한 진단 보조!
            """,
            "lesson": "의료진이 놓칠 수 있는 다양한 요소들을 동시에 분석!"
        },
        {
            "title": "🛒 쇼핑몰 상품 검색",
            "description": """
검색어: "겨울 따뜻한 코트"

🎭 Multiple Heads 분석:
👁️ 계절 Head: "겨울" → 겨울용 의류 카테고리
👁️ 기능 Head: "따뜻한" → 보온성 좋은 제품
👁️ 상품 Head: "코트" → 코트 종류별 분류
👁️ 트렌드 Head: 인기 브랜드, 스타일 고려

🎯 결과: 정확히 원하는 겨울 코트 검색!
            """,
            "lesson": "검색어의 모든 의미를 놓치지 않고 파악!"
        }
    ]
    
    for i, app in enumerate(applications):
        print(f"\n{app['title']}")
        print(app['description'])
        print(f"💡 교훈: {app['lesson']}")
        
        if i < len(applications) - 1:
            input("📖 다음 예시를 보려면 Enter를 눌러주세요...")
    
    print("""
🚀 Multi-Head의 핵심:

🎯 한 가지 관점 < 여러 관점
   - 더 정확하고 완전한 분석
   - 놓치는 정보 최소화
   - 편향된 판단 방지

🧠 인간의 사고와 비슷해요:
   - 우리도 중요한 결정을 할 때 여러 각도에서 생각하죠!
   - AI가 인간처럼 종합적으로 사고하는 방법이에요.
    """)


def main():
    """
    🎓 메인 학습 프로그램
    """
    print("🎭" + "="*60)
    print("  고등학생을 위한 Multi-Head Attention 완전 정복!")
    print("🎭" + "="*60)
    
    print("""
🌟 오늘 배울 내용:
   1. Multi-Head가 뭔지 쉽게 이해하기
   2. 영화 리뷰 비유로 개념 잡기
   3. 실제 Multi-Head 어텐션 보기
   4. 헤드 개수 변화 실험하기
   5. 퀴즈로 실력 확인하기
   6. 실생활 활용 예시 알아보기

⏰ 예상 시간: 약 20-25분
💪 Step 1을 완료했다면 준비 완료!
    """)
    
    input("🚀 시작하려면 Enter를 눌러주세요...")
    
    try:
        # 1. 개념 설명
        explain_multihead_concept()
        
        # 2. 간단한 비유
        simple_multihead_analogy()
        
        # 3. 시각화 데모
        visual_multihead_demo()
        
        # 4. 실험
        multihead_experiment()
        
        # 5. 퀴즈
        multihead_quiz()
        
        # 6. 실생활 응용
        practical_applications()
        
        # 마무리
        print("\n" + "🎉" + "="*60)
        print("    Step 2 완료! 정말 대단해요!")
        print("🎉" + "="*60)
        
        print("""
🏆 오늘 배운 것들:
   ✅ Multi-Head = 여러 관점에서 동시 분석
   ✅ 각 헤드마다 다른 패턴을 발견함
   ✅ 모든 헤드의 정보를 합쳐서 완전한 이해
   ✅ 실생활 AI 서비스에서 널리 사용됨

🎯 다음 단계 예고:
   Step 3에서는 "Positional Encoding"을 배워볼 거예요!
   단어의 순서를 기억하는 방법이에요.
   
   더 궁금하다면:
   python examples/beginner_step3_positional.py
        """)
        
    except KeyboardInterrupt:
        print("\n\n👋 언제든 다시 돌아와서 계속 배워보세요!")
    except Exception as e:
        print(f"\n😅 오류가 발생했어요: {e}")
        print("프로그램을 다시 실행해보세요!")


if __name__ == "__main__":
    main()
