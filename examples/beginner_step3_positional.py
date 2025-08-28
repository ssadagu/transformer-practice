"""
🎓 고등학생을 위한 Step 3: Positional Encoding 이해하기

단어의 순서가 왜 중요한지, 그리고 컴퓨터가 어떻게 순서를 기억하는지 배워봅시다!
마치 줄을 설 때 번호표를 나눠주는 것과 같아요.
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
from components.positional import PositionalEncoding
from components.attention import SelfAttention
from utils.font_setup import setup_korean_font

# 한글 폰트 설정
setup_korean_font()


def explain_order_importance():
    """
    📍 순서가 왜 중요한지 설명하기
    """
    print("📍" + "="*60)
    print("    순서가 왜 중요할까요?")
    print("📍" + "="*60)
    
    print("""
🎭 연극 상황으로 이해해보기:

같은 배우들, 같은 대사지만 순서만 바뀌면...

🎬 장면 1:
   배우A: "안녕하세요"
   배우B: "안녕히 가세요"
   → 만남과 헤어짐의 자연스러운 순서 ✅

🎬 장면 2:  
   배우B: "안녕히 가세요"
   배우A: "안녕하세요"
   → 이상한 순서... 뭔가 어색해요 ❌

💡 똑같은 단어들이지만 순서가 바뀌면 의미가 완전히 달라져요!
    """)
    
    # 실제 문장 예시들
    examples = [
        {
            "original": "고양이가 개를 쫓았다",
            "reversed": "개를 고양이가 쫓았다",
            "meaning": "누가 누구를 쫓는지 완전히 달라요!"
        },
        {
            "original": "학생이 선생님께 질문했다", 
            "reversed": "선생님께 학생이 질문했다",
            "meaning": "문법적으로는 맞지만 강조점이 달라요!"
        },
        {
            "original": "먼저 손을 씻고 나서 밥을 먹어라",
            "reversed": "밥을 먹고 나서 먼저 손을 씻어라", 
            "meaning": "순서가 바뀌면 말이 안 돼요!"
        }
    ]
    
    print("\n📚 더 많은 예시들:")
    for i, ex in enumerate(examples):
        print(f"\n{i+1}. 원래 문장: '{ex['original']}'")
        print(f"   바뀐 문장: '{ex['reversed']}'")
        print(f"   💭 {ex['meaning']}")
    
    print("""
🤖 컴퓨터의 문제:
   - 컴퓨터는 원래 순서를 모릅니다
   - 모든 단어를 동시에 처리해서 빨라요
   - 하지만 순서 정보를 잃어버려요!

💡 해결책: Positional Encoding!
   각 단어에 "나는 몇 번째야!"라는 표시를 붙여주는 거예요.
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def simple_position_analogy():
    """
    🎫 번호표 비유로 설명하기
    """
    print("\n" + "🎫" + "="*60)
    print("    번호표 시스템으로 이해하기")
    print("🎫" + "="*60)
    
    print("""
🏪 음식점 대기 줄 상황:

😅 번호표가 없다면:
   - "김철수님, 이영희님, 박민수님 들어오세요!"
   - 모든 사람이 동시에 일어나서 혼란 😵
   - 누가 먼저 왔는지 모름

😊 번호표가 있다면:
   - 1번: 김철수님 ← 첫 번째 손님
   - 2번: 이영희님 ← 두 번째 손님  
   - 3번: 박민수님 ← 세 번째 손님
   - 순서대로 차례차례 입장! ✅

🤖 컴퓨터도 똑같아요:

😅 Positional Encoding 없다면:
   문장: "고양이가 잠을 잔다"
   컴퓨터: [고양이가, 잠을, 잔다] ← 순서 정보 없음
   결과: "잠을 고양이가 잔다"로 이해할 수도... 😵

😊 Positional Encoding 있다면:
   1번: "고양이가" ← 첫 번째 단어
   2번: "잠을" ← 두 번째 단어
   3번: "잔다" ← 세 번째 단어
   결과: 정확한 순서로 이해! ✅
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def demonstrate_position_encoding():
    """
    🎨 Positional Encoding을 눈으로 보기
    """
    print("\n" + "🎨" + "="*60)
    print("    위치 정보를 그림으로 보기")
    print("🎨" + "="*60)
    
    # 간단한 위치 인코딩 생성
    d_model = 16  # 작은 크기로 이해하기 쉽게
    max_len = 8
    
    pe = PositionalEncoding(d_model, max_len, dropout=0.0)
    pe_matrix = pe.get_encoding(max_len)
    
    print(f"📐 위치 인코딩 크기: {pe_matrix.shape}")
    print(f"   - {max_len}개 위치 × {d_model}개 차원")
    
    # 간단한 문장으로 예시
    words = ["나는", "학교에", "매일", "간다"]
    print(f"\n📝 예제 문장: {' '.join(words)}")
    
    print("\n🔢 각 위치별 고유 번호 (처음 4개 차원만):")
    print("-" * 40)
    
    for i, word in enumerate(words):
        if i < pe_matrix.size(0):
            pos_values = pe_matrix[i, :4].numpy()
            print(f"위치 {i+1} ('{word}'): [{pos_values[0]:.3f}, {pos_values[1]:.3f}, {pos_values[2]:.3f}, {pos_values[3]:.3f}...]")
    
    # 시각화
    plt.figure(figsize=(12, 8))
    
    # 전체 패턴 보기
    plt.subplot(2, 2, 1)
    plt.imshow(pe_matrix.T, cmap='RdBu_r', aspect='auto')
    plt.title('🌈 전체 위치 인코딩 패턴')
    plt.xlabel('위치 (단어 순서)')
    plt.ylabel('차원')
    plt.colorbar(label='값')
    
    # 처음 몇 개 차원의 변화
    plt.subplot(2, 2, 2)
    positions = np.arange(max_len)
    for i in range(min(4, d_model)):
        plt.plot(positions, pe_matrix[:, i], 'o-', label=f'차원 {i+1}', alpha=0.8)
    plt.title('📈 차원별 위치 변화')
    plt.xlabel('위치')
    plt.ylabel('값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 위치별 유사도
    plt.subplot(2, 2, 3)
    similarities = []
    for i in range(max_len):
        sim = torch.cosine_similarity(pe_matrix[0:1], pe_matrix[i:i+1], dim=1).item()
        similarities.append(sim)
    
    plt.plot(positions, similarities, 'go-', linewidth=2, markersize=8)
    plt.title('📍 위치 0과의 유사도')
    plt.xlabel('위치')
    plt.ylabel('유사도')
    plt.grid(True, alpha=0.3)
    
    # 몇 개 위치만 히트맵으로
    plt.subplot(2, 2, 4)
    small_matrix = pe_matrix[:4, :8]  # 4위치 × 8차원
    sns.heatmap(small_matrix.numpy(), 
                annot=True, fmt='.2f', 
                xticklabels=[f'차원{i+1}' for i in range(8)],
                yticklabels=words,
                cmap='RdBu_r', center=0)
    plt.title('🔍 위치별 인코딩 값')
    
    plt.tight_layout()
    plt.show()
    
    print("""
🎉 위치 인코딩의 특징을 발견했어요!

💡 발견한 것들:
   ✅ 각 위치마다 고유한 패턴을 가져요
   ✅ 규칙적인 파도 모양 (사인/코사인 함수)
   ✅ 위치가 다르면 패턴도 달라요
   ✅ 컴퓨터가 위치를 구별할 수 있어요!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def position_importance_experiment():
    """
    🧪 위치 정보의 중요성 실험
    """
    print("\n" + "🧪" + "="*60)
    print("    위치 정보 실험실")
    print("🧪" + "="*60)
    
    print("""
🔬 실험: 같은 문장을 위치 정보 있을 때와 없을 때 비교!

실험 문장: "고양이가 개를 쫓았다"
    """)
    
    # 실험 설정
    d_model = 32
    words = ["고양이가", "개를", "쫓았다"]
    
    # 동일한 임베딩 생성 (단어 의미만, 위치 정보 없음)
    identical_embeddings = torch.ones(1, len(words), d_model)
    
    # Positional Encoding 생성
    pe = PositionalEncoding(d_model, len(words), dropout=0.0)
    
    # Self-Attention 모델
    attention_model = SelfAttention(d_model, dropout=0.0)
    
    print("🧠 실험 진행 중...")
    
    with torch.no_grad():
        # 1. 위치 정보 없이
        print("\n1️⃣ 위치 정보 없이 (모든 단어가 똑같음):")
        _, attention_no_pos = attention_model(identical_embeddings, return_attention=True)
        print("   어텐션 패턴을 분석해보세요...")
        
        # 2. 위치 정보 추가
        print("\n2️⃣ 위치 정보 추가 후:")
        embeddings_with_pos = pe(identical_embeddings.clone())
        _, attention_with_pos = attention_model(embeddings_with_pos, return_attention=True)
        print("   이제 어떻게 달라졌을까요?")
    
    # 비교 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 위치 정보 없음
    im1 = axes[0].imshow(attention_no_pos[0].numpy(), cmap='Blues')
    axes[0].set_title('❌ 위치 정보 없음\n(모든 단어가 동일)', fontsize=12)
    axes[0].set_xticks(range(len(words)))
    axes[0].set_yticks(range(len(words)))
    axes[0].set_xticklabels(words, rotation=45)
    axes[0].set_yticklabels(words)
    plt.colorbar(im1, ax=axes[0])
    
    # 위치 정보 있음
    im2 = axes[1].imshow(attention_with_pos[0].numpy(), cmap='Blues')
    axes[1].set_title('✅ 위치 정보 있음\n(각 단어가 고유함)', fontsize=12)
    axes[1].set_xticks(range(len(words)))
    axes[1].set_yticks(range(len(words)))
    axes[1].set_xticklabels(words, rotation=45)
    axes[1].set_yticklabels(words)
    plt.colorbar(im2, ax=axes[1])
    
    plt.suptitle('🔬 위치 정보의 효과 비교', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # 결과 분석
    attention_no_pos_np = attention_no_pos[0].numpy()
    attention_with_pos_np = attention_with_pos[0].numpy()
    
    print("\n📊 실험 결과 분석:")
    print("-" * 30)
    
    # 균등성 측정 (모든 값이 비슷한지)
    std_no_pos = np.std(attention_no_pos_np)
    std_with_pos = np.std(attention_with_pos_np)
    
    print(f"📈 어텐션 분산 (다양성):")
    print(f"   위치 정보 없음: {std_no_pos:.4f} (낮음 = 모든 곳에 균등하게 집중)")
    print(f"   위치 정보 있음: {std_with_pos:.4f} (높음 = 선택적으로 집중)")
    
    # 자기 자신에 대한 어텐션
    diag_no_pos = np.mean(np.diag(attention_no_pos_np))
    diag_with_pos = np.mean(np.diag(attention_with_pos_np))
    
    print(f"\n🔍 자기 자신 집중도:")
    print(f"   위치 정보 없음: {diag_no_pos:.3f}")
    print(f"   위치 정보 있음: {diag_with_pos:.3f}")
    
    print("""
🎯 실험 결론:

❌ 위치 정보가 없으면:
   - 모든 단어가 똑같아 보임
   - 어디에 집중해야 할지 모름
   - 균등하게 분산된 어텐션

✅ 위치 정보가 있으면:
   - 각 단어가 고유해짐  
   - 더 정확한 어텐션 패턴
   - 문장의 순서를 이해함!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def position_quiz():
    """
    🧩 위치 인코딩 퀴즈
    """
    print("\n" + "🧩" + "="*60)
    print("    위치 인코딩 퀴즈")
    print("🧩" + "="*60)
    
    questions = [
        {
            "question": "다음 중 순서가 바뀌면 의미가 완전히 달라지는 문장은?",
            "options": [
                "사과와 배를 먹었다",
                "고양이가 개를 쫓았다", 
                "빨간색 파란색이 예쁘다",
                "학교에 친구와 갔다"
            ],
            "correct": 1,
            "explanation": "'고양이가 개를 쫓았다'와 '개가 고양이를 쫓았다'는 완전히 다른 상황이에요!"
        },
        {
            "question": "Positional Encoding은 어떤 수학 함수를 사용할까요?",
            "options": [
                "직선 함수 (y = x)",
                "사인과 코사인 함수",
                "제곱 함수 (y = x²)", 
                "로그 함수"
            ],
            "correct": 1,
            "explanation": "사인과 코사인 함수는 주기적인 패턴을 만들어 각 위치마다 고유한 신호를 만들어요!"
        },
        {
            "question": "위치 정보가 없으면 어떤 문제가 생길까요?",
            "options": [
                "계산이 느려져요",
                "메모리를 많이 써요",
                "단어의 순서를 구별할 수 없어요",
                "어텐션이 계산되지 않아요"
            ],
            "correct": 2,
            "explanation": "위치 정보가 없으면 '고양이가 개를 쫓았다'와 '개가 고양이를 쫓았다'를 구별할 수 없어요!"
        },
        {
            "question": "음식점 번호표 비유에서, Positional Encoding의 역할은?",
            "options": [
                "음식 주문하기",
                "손님 이름 부르기", 
                "대기 순서 알려주기",
                "계산하기"
            ],
            "correct": 2,
            "explanation": "번호표가 대기 순서를 알려주듯, Positional Encoding은 단어의 순서를 알려줘요!"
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
            print("🎉 정답! 완벽해요!")
            score += 1
        else:
            print(f"😅 아쉬워요. 정답은 '{q['options'][q['correct']]}'입니다.")
        
        print(f"💡 해설: {q['explanation']}")
        print("-" * 50)
    
    print(f"\n🏆 최종 점수: {score}/{len(questions)}")
    
    if score == len(questions):
        print("🌟 완벽해요! Positional Encoding 전문가예요!")
    elif score >= len(questions) // 2:
        print("👍 잘했어요! 개념을 잘 이해하고 있어요!")
    else:
        print("💪 조금 더 연습하면 금방 늘 거예요!")
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def real_world_applications():
    """
    🌍 실생활 Positional Encoding 활용
    """
    print("\n" + "🌍" + "="*60)
    print("    실생활에서 순서가 중요한 경우들")
    print("🌍" + "="*60)
    
    applications = [
        {
            "title": "🗣️ 음성 인식 (시리, 빅스비)",
            "description": """
사용자: "내일 오후 3시에 알람 설정해줘"

❌ 순서 정보 없이:
   ["내일", "오후", "3시에", "알람", "설정해줘"] → 무작위 순서
   AI: "알람 3시에 내일 설정해줘 오후?" 😵

✅ 순서 정보 있으면:
   1. "내일" 2. "오후" 3. "3시에" 4. "알람" 5. "설정해줘"
   AI: "내일 오후 3시 알람을 설정할게요!" ✅
            """,
            "lesson": "음성 명령의 정확한 이해를 위해 단어 순서가 필수!"
        },
        {
            "title": "🌐 구글 번역",
            "description": """
영어: "I gave my friend a book"
한국어: "나는 친구에게 책을 주었다"

❌ 순서 무시:
   "book a friend my gave I" → "책을 친구 내 주었다 나는"

✅ 순서 고려:
   올바른 번역: "나는 친구에게 책을 주었다"
   
   각 언어의 문법 순서를 정확히 파악!
            """,
            "lesson": "번역에서는 원문과 번역문 모두의 어순이 중요!"
        },
        {
            "title": "📱 메시지 자동완성",
            "description": """
사용자 입력: "오늘 날씨가 정말"

❌ 순서 정보 없이:
   추천: "정말 오늘 날씨가" (이상한 문장)

✅ 순서 정보 있으면:
   추천: "오늘 날씨가 정말 좋네요" ✅
         "오늘 날씨가 정말 더워요" ✅
         "오늘 날씨가 정말 추워요" ✅
            """,
            "lesson": "자연스러운 문장 생성을 위해 순서가 중요!"
        },
        {
            "title": "📺 유튜브 자막 생성",
            "description": """
영상 음성: "안녕하세요 여러분 오늘은 맛있는 요리를 해보겠습니다"

❌ 순서 무시:
   자막: "요리를 해보겠습니다 안녕하세요 맛있는 오늘은 여러분"

✅ 순서 고려:
   자막: "안녕하세요 여러분, 오늘은 맛있는 요리를 해보겠습니다"
   
   시간 순서대로 정확한 자막 생성!
            """,
            "lesson": "음성을 텍스트로 변환할 때 시간 순서가 핵심!"
        }
    ]
    
    for i, app in enumerate(applications):
        print(f"\n{app['title']}")
        print(app['description'])
        print(f"💡 교훈: {app['lesson']}")
        
        if i < len(applications) - 1:
            input("📖 다음 예시를 보려면 Enter를 눌러주세요...")
    
    print("""
🚀 Positional Encoding의 핵심:

📍 순서 = 의미
   - 같은 단어라도 순서가 다르면 다른 의미
   - AI가 인간처럼 순서를 이해하게 해줌
   - 모든 언어 AI의 필수 기술!

🧠 인간도 순서를 중요하게 생각해요:
   - "먼저 손 씻고 밥 먹어" vs "밥 먹고 손 씻어"
   - "오늘 학교 갔다" vs "학교 오늘 갔다"
   - 자연스러운 대화를 위해 순서가 필요!
    """)


def main():
    """
    🎓 메인 학습 프로그램
    """
    print("📍" + "="*60)
    print("  고등학생을 위한 Positional Encoding 완전 정복!")
    print("📍" + "="*60)
    
    print("""
🌟 오늘 배울 내용:
   1. 순서가 왜 중요한지 이해하기
   2. 번호표 비유로 개념 잡기
   3. 실제 위치 인코딩 보기
   4. 위치 정보 중요성 실험하기
   5. 퀴즈로 실력 확인하기
   6. 실생활 활용 예시 알아보기

⏰ 예상 시간: 약 20-25분
💪 Step 1, 2를 완료했다면 준비 완료!
    """)
    
    input("🚀 시작하려면 Enter를 눌러주세요...")
    
    try:
        # 1. 순서의 중요성
        explain_order_importance()
        
        # 2. 번호표 비유
        simple_position_analogy()
        
        # 3. 위치 인코딩 시각화
        demonstrate_position_encoding()
        
        # 4. 중요성 실험
        position_importance_experiment()
        
        # 5. 퀴즈
        position_quiz()
        
        # 6. 실생활 응용
        real_world_applications()
        
        # 마무리
        print("\n" + "🎉" + "="*60)
        print("    Step 3 완료! 정말 훌륭해요!")
        print("🎉" + "="*60)
        
        print("""
🏆 오늘 배운 것들:
   ✅ 순서는 의미를 결정하는 중요한 요소
   ✅ Positional Encoding = 컴퓨터용 번호표
   ✅ 사인/코사인 함수로 고유한 위치 패턴 생성
   ✅ 위치 정보가 있어야 정확한 이해 가능
   ✅ 모든 언어 AI에서 필수적으로 사용

🎯 지금까지의 여정:
   Step 1: Attention (어디에 집중할까?)
   Step 2: Multi-Head (여러 관점에서 보기)
   Step 3: Positional Encoding (순서 기억하기) ← 현재 위치

🚀 다음 단계:
   이제 모든 기본 요소를 배웠어요!
   완전한 Transformer 데모를 체험해보세요:
   
   python examples/beginner_complete_demo.py
        """)
        
    except KeyboardInterrupt:
        print("\n\n👋 언제든 다시 돌아와서 계속 배워보세요!")
    except Exception as e:
        print(f"\n😅 오류가 발생했어요: {e}")
        print("프로그램을 다시 실행해보세요!")


if __name__ == "__main__":
    main()
