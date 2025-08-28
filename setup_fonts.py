#!/usr/bin/env python3
"""
한글 폰트 설정 및 테스트 스크립트

이 스크립트를 실행하면:
1. 시스템에 맞는 한글 폰트 자동 설정
2. 한글 표시 테스트
3. 문제가 있을 경우 해결 방법 안내
"""

import sys
from pathlib import Path

# 프로젝트 루트 디렉토리 추가
sys.path.append(str(Path(__file__).parent))

from utils.font_setup import (
    setup_korean_font, 
    test_korean_display, 
    print_font_info,
    install_font_guide,
    get_available_korean_fonts
)

def main():
    """
    메인 실행 함수
    """
    print("🎨" + "="*50)
    print("   Transformer 프로젝트 한글 폰트 설정")
    print("🎨" + "="*50)
    
    print("\n1️⃣ 현재 시스템 폰트 정보 확인")
    print("-" * 30)
    print_font_info()
    
    print("\n2️⃣ 한글 폰트 자동 설정")
    print("-" * 30)
    setup_korean_font()
    
    print("\n3️⃣ 한글 표시 테스트")
    print("-" * 30)
    print("잠시 후 그래프가 나타납니다...")
    test_korean_display()
    
    print("\n4️⃣ 결과 확인")
    print("-" * 30)
    
    while True:
        user_input = input("방금 나타난 그래프에서 한글이 정상적으로 보였나요? (y/n): ").lower().strip()
        
        if user_input in ['y', 'yes', '네', 'ㅇ', 'ㅗ']:
            print("🎉 축하합니다! 한글 폰트 설정이 완료되었습니다!")
            print("이제 Transformer 학습 프로그램에서 한글이 정상적으로 표시될 것입니다.")
            
            print("\n🚀 다음 단계:")
            print("python examples/beginner_step1_attention.py")
            break
            
        elif user_input in ['n', 'no', '아니오', 'ㄴ', '안']:
            print("😅 한글이 깨져서 나타났네요. 폰트 설치가 필요합니다.")
            print("\n" + "="*50)
            install_font_guide()
            print("\n" + "="*50)
            
            print("폰트 설치 후 다시 이 스크립트를 실행해주세요:")
            print("python setup_fonts.py")
            break
            
        else:
            print("y(네) 또는 n(아니오)로 답해주세요.")
    
    print("\n📖 추가 도움말:")
    print("- 문제가 계속되면 BEGINNER_GUIDE.md를 참고하세요")
    print("- 또는 기본 설정으로 진행하셔도 됩니다 (일부 한글이 영어로 표시될 수 있음)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 설정을 중단했습니다. 언제든 다시 실행하세요!")
    except Exception as e:
        print(f"\n😅 오류가 발생했습니다: {e}")
        print("기본 설정으로 진행하시거나, 문제를 해결한 후 다시 시도해주세요.")
