"""
🎓 고등학생을 위한 완전한 Transformer 데모

지금까지 배운 모든 내용을 종합해서 실제로 작동하는 
간단한 AI를 만들어보고 체험해봅시다!
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import time

# 상위 디렉토리의 components 모듈 임포트
sys.path.append(str(Path(__file__).parent.parent))

from components.attention import SelfAttention
from components.multi_head import MultiHeadAttention
from components.positional import PositionalEncoding
from components.feedforward import FeedForward
from components.encoder import TransformerEncoder
from utils.font_setup import setup_korean_font

# 한글 폰트 설정
setup_korean_font()


def welcome_message():
    """
    🎉 환영 메시지
    """
    print("🎉" + "="*60)
    print("     고등학생을 위한 Transformer 완전 체험!")
    print("🎉" + "="*60)
    
    print("""
🌟 축하해요! 드디어 마지막 단계에 도착했어요!

지금까지 배운 것들:
✅ Step 1: Attention - 중요한 부분에 집중하기
✅ Step 2: Multi-Head - 여러 관점에서 보기  
✅ Step 3: Positional Encoding - 순서 기억하기

🚀 오늘 할 일:
   이 모든 기술을 합쳐서 실제로 작동하는 AI를 만들고
   직접 사용해볼 거예요!

⏰ 예상 시간: 약 25-30분
💪 준비됐나요? 진짜 AI를 만들어봅시다!
    """)
    
    input("🚀 시작하려면 Enter를 눌러주세요...")


def explain_complete_architecture():
    """
    🏗️ 완전한 Transformer 구조 설명
    """
    print("\n" + "🏗️" + "="*60)
    print("    완전한 Transformer 만들기")
    print("🏗️" + "="*60)
    
    print("""
🏰 Transformer = 레고 블록을 조립하는 것과 같아요!

🧩 지금까지 만든 블록들:
   
   1️⃣ Attention 블록
      "어디에 집중할까?" - 중요한 부분 찾기
   
   2️⃣ Multi-Head 블록  
      "여러 관점에서 보자!" - 다양한 시각으로 분석
   
   3️⃣ Positional Encoding 블록
      "순서를 기억하자!" - 위치 정보 추가
   
   4️⃣ Feed Forward 블록
      "더 깊이 생각해보자!" - 복잡한 패턴 학습

🏗️ 이제 이 블록들을 조립해서 완전한 AI를 만들어요!
    """)
    
    # ASCII 아트로 구조 설명
    print("""
📐 Transformer 구조도:

    입력 문장
        ↓
   [단어 → 숫자 변환]
        ↓  
   [위치 정보 추가] ← Positional Encoding
        ↓
   ┌─────────────────┐
   │  Multi-Head     │ ← 여러 관점에서 보기
   │  Attention      │
   └─────────────────┘
        ↓
   ┌─────────────────┐
   │  Feed Forward   │ ← 깊이 있게 생각하기
   │  Network        │
   └─────────────────┘
        ↓
   [이 과정을 여러 번 반복]
        ↓
    최종 이해!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def create_simple_ai():
    """
    🤖 간단한 AI 만들기
    """
    print("\n" + "🤖" + "="*60)
    print("    우리만의 AI 만들기")
    print("🤖" + "="*60)
    
    print("🔧 AI 제작 중... 잠시만 기다려주세요!")
    
    # 간단한 AI 설정
    vocab_size = 20  # 작은 어휘로 빠르게
    d_model = 64     # 작은 모델로 빠르게
    num_heads = 4    # 4개 관점
    num_layers = 2   # 2층 깊이
    
    # Transformer 모델 생성
    ai_model = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )
    
    # 간단한 어휘 사전
    vocabulary = {
        '<PAD>': 0, '<START>': 1, '<END>': 2,
        '나': 3, '너': 4, '우리': 5,
        '학교': 6, '집': 7, '공원': 8,
        '가다': 9, '오다': 10, '보다': 11,
        '좋다': 12, '나쁘다': 13, '예쁘다': 14,
        '크다': 15, '작다': 16, '빠르다': 17,
        '을': 18, '를': 19
    }
    
    # 역방향 어휘 사전
    id_to_word = {v: k for k, v in vocabulary.items()}
    
    print("✅ AI 제작 완료!")
    print(f"🧠 모델 정보:")
    print(f"   - 어휘 크기: {vocab_size}개 단어")
    print(f"   - 모델 차원: {d_model}")
    print(f"   - 어텐션 헤드: {num_heads}개")
    print(f"   - 레이어 깊이: {num_layers}층")
    
    total_params = sum(p.numel() for p in ai_model.parameters())
    print(f"   - 총 파라미터: {total_params:,}개")
    
    print(f"\n📚 AI가 아는 단어들:")
    words = [word for word, idx in vocabulary.items() if idx > 2]  # 특수 토큰 제외
    for i in range(0, len(words), 6):  # 6개씩 한 줄에
        line = " ".join(words[i:i+6])
        print(f"   {line}")
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")
    
    return ai_model, vocabulary, id_to_word


def demonstrate_ai_thinking(ai_model, vocabulary, id_to_word):
    """
    🧠 AI의 사고 과정 보여주기
    """
    print("\n" + "🧠" + "="*60)
    print("    AI의 사고 과정 들여다보기")
    print("🧠" + "="*60)
    
    # 간단한 문장 예시
    sentence = "나 학교 가다"
    words = sentence.split()
    
    print(f"📝 예제 문장: '{sentence}'")
    print("🤖 AI가 이 문장을 어떻게 이해하는지 볼까요?")
    
    # 단어를 숫자로 변환
    word_ids = [vocabulary.get(word, 0) for word in words]
    input_tensor = torch.tensor(word_ids).unsqueeze(0)  # 배치 차원 추가
    
    print(f"\n1️⃣ 단어 → 숫자 변환:")
    for word, id in zip(words, word_ids):
        print(f"   '{word}' → {id}")
    
    print(f"\n2️⃣ AI 분석 시작...")
    
    # AI로 분석 (어텐션 가중치 포함)
    with torch.no_grad():
        output, all_attention = ai_model(input_tensor, return_attention=True)
    
    print(f"   ✅ {len(all_attention)}개 레이어에서 분석 완료!")
    
    # 각 레이어의 어텐션 패턴 시각화
    print(f"\n3️⃣ AI의 생각 과정:")
    
    fig, axes = plt.subplots(1, len(all_attention), figsize=(12, 4))
    if len(all_attention) == 1:
        axes = [axes]
    
    for layer_idx, layer_attention in enumerate(all_attention):
        # 모든 헤드의 평균 어텐션
        avg_attention = layer_attention[0].mean(dim=0).numpy()
        
        # 시각화
        im = axes[layer_idx].imshow(avg_attention, cmap='Blues')
        axes[layer_idx].set_title(f'{layer_idx + 1}층 생각')
        axes[layer_idx].set_xticks(range(len(words)))
        axes[layer_idx].set_yticks(range(len(words)))
        axes[layer_idx].set_xticklabels(words)
        axes[layer_idx].set_yticklabels(words)
        
        # 값 표시
        for i in range(len(words)):
            for j in range(len(words)):
                text = axes[layer_idx].text(j, i, f'{avg_attention[i, j]:.2f}',
                                          ha="center", va="center", 
                                          color="white" if avg_attention[i, j] > 0.5 else "black")
        
        plt.colorbar(im, ax=axes[layer_idx], fraction=0.046, pad=0.04)
        
        # 각 레이어에서 가장 강한 관계 찾기
        max_attention = 0
        best_pair = None
        for i in range(len(words)):
            for j in range(len(words)):
                if i != j and avg_attention[i, j] > max_attention:
                    max_attention = avg_attention[i, j]
                    best_pair = (words[i], words[j])
        
        if best_pair:
            print(f"   {layer_idx + 1}층: '{best_pair[0]}' ↔ '{best_pair[1]}' 관계 발견! ({max_attention:.3f})")
    
    plt.suptitle('🧠 AI의 레이어별 사고 과정', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("""
🎉 AI의 사고 과정을 봤어요!

💡 발견한 것들:
   - 각 레이어마다 다른 패턴을 발견해요
   - 깊은 레이어일수록 더 복잡한 관계를 이해해요
   - 여러 단계를 거쳐 문장을 완전히 이해해요!
    """)
    
    input("📖 다음으로 넘어가려면 Enter를 눌러주세요...")


def interactive_ai_experiment(ai_model, vocabulary, id_to_word):
    """
    🎮 AI와 상호작용 실험
    """
    print("\n" + "🎮" + "="*60)
    print("    AI와 함께 실험하기")
    print("🎮" + "="*60)
    
    print("""
🎯 실험 메뉴:
   어떤 실험을 해볼까요?
   
   1. 문장 비교 실험
   2. 단어 순서 바꾸기 실험  
   3. 어텐션 패턴 탐험
   4. AI 능력 테스트
    """)
    
    experiments = {
        1: sentence_comparison_experiment,
        2: word_order_experiment,
        3: attention_exploration,
        4: ai_capability_test
    }
    
    while True:
        try:
            choice = int(input("\n실험 번호를 선택하세요 (1-4): "))
            if 1 <= choice <= 4:
                break
            else:
                print("1-4 사이의 숫자를 입력해주세요!")
        except ValueError:
            print("숫자를 입력해주세요!")
    
    print(f"\n🚀 실험 {choice}번을 시작합니다!")
    experiments[choice](ai_model, vocabulary, id_to_word)


def sentence_comparison_experiment(ai_model, vocabulary, id_to_word):
    """
    📊 문장 비교 실험
    """
    print("\n🔬 문장 비교 실험")
    print("-" * 30)
    
    test_sentences = [
        "나 학교 가다",
        "너 집 가다", 
        "우리 공원 가다"
    ]
    
    print("📝 테스트 문장들:")
    for i, sentence in enumerate(test_sentences):
        print(f"   {i+1}. {sentence}")
    
    print("\n🧠 AI가 각 문장을 어떻게 다르게 이해하는지 볼까요?")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for i, sentence in enumerate(test_sentences):
        words = sentence.split()
        word_ids = [vocabulary.get(word, 0) for word in words]
        input_tensor = torch.tensor(word_ids).unsqueeze(0)
        
        with torch.no_grad():
            _, all_attention = ai_model(input_tensor, return_attention=True)
        
        # 마지막 레이어의 평균 어텐션
        final_attention = all_attention[-1][0].mean(dim=0).numpy()
        
        im = axes[i].imshow(final_attention, cmap='Blues')
        axes[i].set_title(f'"{sentence}"')
        axes[i].set_xticks(range(len(words)))
        axes[i].set_yticks(range(len(words)))
        axes[i].set_xticklabels(words)
        axes[i].set_yticklabels(words)
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        # 가장 강한 관계 출력
        max_val = 0
        best_pair = None
        for row in range(len(words)):
            for col in range(len(words)):
                if row != col and final_attention[row, col] > max_val:
                    max_val = final_attention[row, col]
                    best_pair = (words[row], words[col])
        
        if best_pair:
            print(f"   문장 {i+1}: '{best_pair[0]}' ↔ '{best_pair[1]}' 강한 연결 ({max_val:.3f})")
    
    plt.suptitle('📊 문장별 AI의 이해 패턴', fontsize=14)
    plt.tight_layout()
    plt.show()


def word_order_experiment(ai_model, vocabulary, id_to_word):
    """
    🔄 단어 순서 바꾸기 실험
    """
    print("\n🔄 단어 순서 바꾸기 실험")
    print("-" * 30)
    
    original = "나 학교 가다"
    shuffled = "가다 나 학교"
    
    print(f"📝 원래 문장: '{original}'")
    print(f"🔀 섞은 문장: '{shuffled}'")
    print("\n🤔 AI가 이 두 문장을 어떻게 다르게 볼까요?")
    
    sentences = [original, shuffled]
    titles = ["원래 순서", "바뀐 순서"]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i, (sentence, title) in enumerate(zip(sentences, titles)):
        words = sentence.split()
        word_ids = [vocabulary.get(word, 0) for word in words]
        input_tensor = torch.tensor(word_ids).unsqueeze(0)
        
        with torch.no_grad():
            _, all_attention = ai_model(input_tensor, return_attention=True)
        
        final_attention = all_attention[-1][0].mean(dim=0).numpy()
        
        im = axes[i].imshow(final_attention, cmap='Blues')
        axes[i].set_title(f'{title}\n"{sentence}"')
        axes[i].set_xticks(range(len(words)))
        axes[i].set_yticks(range(len(words)))
        axes[i].set_xticklabels(words)
        axes[i].set_yticklabels(words)
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    
    plt.suptitle('🔄 순서 변화가 AI 이해에 미치는 영향', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("💡 결과: 단어 순서가 바뀌면 AI의 이해 패턴도 완전히 달라져요!")


def attention_exploration(ai_model, vocabulary, id_to_word):
    """
    🔍 어텐션 패턴 탐험
    """
    print("\n🔍 어텐션 패턴 탐험")
    print("-" * 30)
    
    sentence = "나 학교 가다"
    words = sentence.split()
    word_ids = [vocabulary.get(word, 0) for word in words]
    input_tensor = torch.tensor(word_ids).unsqueeze(0)
    
    print(f"📝 문장: '{sentence}'")
    print("🎭 각 헤드가 어떤 다른 패턴을 찾는지 볼까요?")
    
    with torch.no_grad():
        _, all_attention = ai_model(input_tensor, return_attention=True)
    
    # 첫 번째 레이어의 모든 헤드 보기
    first_layer_attention = all_attention[0][0]  # (num_heads, seq_len, seq_len)
    num_heads = first_layer_attention.shape[0]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    head_names = ["관계 탐지기", "패턴 분석기", "구조 파악기", "의미 연결기"]
    
    for head_idx in range(num_heads):
        head_attention = first_layer_attention[head_idx].numpy()
        
        im = axes[head_idx].imshow(head_attention, cmap='Blues')
        axes[head_idx].set_title(f'{head_names[head_idx]}\n(Head {head_idx + 1})')
        axes[head_idx].set_xticks(range(len(words)))
        axes[head_idx].set_yticks(range(len(words)))
        axes[head_idx].set_xticklabels(words)
        axes[head_idx].set_yticklabels(words)
        plt.colorbar(im, ax=axes[head_idx], fraction=0.046, pad=0.04)
        
        # 이 헤드의 특별한 발견
        max_val = 0
        best_pair = None
        for i in range(len(words)):
            for j in range(len(words)):
                if i != j and head_attention[i, j] > max_val:
                    max_val = head_attention[i, j]
                    best_pair = (words[i], words[j])
        
        if best_pair:
            print(f"   {head_names[head_idx]}: '{best_pair[0]}' ↔ '{best_pair[1]}' 발견!")
    
    plt.suptitle('🎭 Multi-Head의 다양한 관점들', fontsize=14)
    plt.tight_layout()
    plt.show()


def ai_capability_test(ai_model, vocabulary, id_to_word):
    """
    🧪 AI 능력 테스트
    """
    print("\n🧪 AI 능력 테스트")
    print("-" * 30)
    
    test_cases = [
        {
            "sentence": "나 크다",
            "description": "간단한 주어-형용사 관계"
        },
        {
            "sentence": "너 학교 보다",
            "description": "주어-목적어-동사 관계"
        },
        {
            "sentence": "우리 공원 좋다",
            "description": "복수 주어와 형용사"
        }
    ]
    
    print("🎯 AI의 이해력을 테스트해볼까요?")
    
    for i, test in enumerate(test_cases):
        print(f"\n테스트 {i+1}: '{test['sentence']}'")
        print(f"설명: {test['description']}")
        
        words = test['sentence'].split()
        word_ids = [vocabulary.get(word, 0) for word in words]
        input_tensor = torch.tensor(word_ids).unsqueeze(0)
        
        with torch.no_grad():
            output, all_attention = ai_model(input_tensor, return_attention=True)
        
        # 간단한 분석
        final_attention = all_attention[-1][0].mean(dim=0).numpy()
        
        # 가장 강한 연결 찾기
        max_connection = 0
        best_connection = None
        
        for row in range(len(words)):
            for col in range(len(words)):
                if row != col and final_attention[row, col] > max_connection:
                    max_connection = final_attention[row, col]
                    best_connection = (words[row], words[col])
        
        if best_connection:
            stars = "⭐" * max(1, int(max_connection * 5))
            print(f"   AI 분석: '{best_connection[0]}' ↔ '{best_connection[1]}' ({max_connection:.3f}) {stars}")
        
        # 대각선 집중도 (자기 자신에 대한 어텐션)
        diagonal_attention = np.mean(np.diag(final_attention))
        print(f"   자기 집중도: {diagonal_attention:.3f}")
    
    print("""
📊 테스트 완료!

💡 AI의 특징:
   - 단어들 사이의 관계를 자동으로 찾아요
   - 문법적 패턴을 이해해요
   - 각 단어의 중요도를 계산해요
    """)


def final_summary():
    """
    🎓 최종 정리
    """
    print("\n" + "🎓" + "="*60)
    print("    완전한 Transformer 학습 완료!")
    print("🎓" + "="*60)
    
    print("""
🏆 축하합니다! 정말 대단한 여행이었어요!

📚 지금까지 배운 모든 것들:

🎯 Step 1: Attention (어텐션)
   ✅ 중요한 부분에 집중하는 방법
   ✅ Query, Key, Value의 개념
   ✅ 단어 관계 자동 발견

🎭 Step 2: Multi-Head Attention
   ✅ 여러 관점에서 동시 분석
   ✅ 각 헤드의 전문 분야
   ✅ 종합적인 이해

📍 Step 3: Positional Encoding  
   ✅ 순서 정보의 중요성
   ✅ 번호표 시스템
   ✅ 사인/코사인 패턴

🤖 Complete Demo: 실제 AI 체험
   ✅ 모든 기술의 통합
   ✅ AI 사고 과정 관찰
   ✅ 상호작용 실험
    """)
    
    print("""
🌟 이제 여러분은:
   - Transformer가 어떻게 작동하는지 완전히 이해했어요
   - 각 구성 요소의 역할을 알고 있어요
   - 실제 AI의 사고 과정을 경험했어요
   - ChatGPT, Claude 같은 AI가 어떻게 만들어지는지 알아요!

🚀 다음 단계 추천:
   1. 더 큰 모델로 실험해보기
   2. 실제 데이터로 훈련해보기
   3. 다른 AI 기술들 탐험하기
   4. 자신만의 AI 프로젝트 시작하기

💡 기억하세요:
   "복잡해 보이는 AI도 결국 여러분이 배운 간단한 원리들의 조합이에요!"
    """)
    
    print("""
🎁 특별 선물:
   여러분은 이제 다른 사람들에게 AI를 설명할 수 있어요!
   친구들에게 자랑해보세요! 😊

📞 더 궁금한 게 있다면:
   - 각 Step을 다시 실행해보세요
   - 다른 문장들로 실험해보세요
   - 코드를 직접 수정해보세요

🎉 정말 수고했어요! 여러분은 이제 AI 전문가예요!
    """)


def main():
    """
    🎓 메인 프로그램
    """
    try:
        # 1. 환영 메시지
        welcome_message()
        
        # 2. 구조 설명
        explain_complete_architecture()
        
        # 3. AI 생성
        ai_model, vocabulary, id_to_word = create_simple_ai()
        
        # 4. AI 사고 과정 시연
        demonstrate_ai_thinking(ai_model, vocabulary, id_to_word)
        
        # 5. 상호작용 실험
        interactive_ai_experiment(ai_model, vocabulary, id_to_word)
        
        # 6. 최종 정리
        final_summary()
        
    except KeyboardInterrupt:
        print("\n\n👋 언제든 다시 돌아와서 AI와 놀아보세요!")
    except Exception as e:
        print(f"\n😅 오류가 발생했어요: {e}")
        print("프로그램을 다시 실행해보세요!")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
