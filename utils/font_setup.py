"""
한글 폰트 설정 유틸리티

matplotlib에서 한글이 깨지는 문제를 해결하는 설정들을 모아놓은 모듈입니다.
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform
import warnings

def setup_korean_font():
    """
    운영체제별로 한글 폰트를 자동으로 설정합니다.
    """
    system = platform.system()
    
    try:
        if system == 'Darwin':  # macOS
            # macOS에서 사용 가능한 한글 폰트들 (우선순위대로)
            font_candidates = [
                'AppleGothic',
                'Apple SD Gothic Neo',
                'Nanum Gothic',
                'NanumGothic',
                'Malgun Gothic',
                'DejaVu Sans'
            ]
            
        elif system == 'Windows':  # Windows
            font_candidates = [
                'Malgun Gothic',
                'Nanum Gothic',
                'NanumGothic',
                'Arial Unicode MS',
                'DejaVu Sans'
            ]
            
        else:  # Linux
            font_candidates = [
                'Nanum Gothic',
                'NanumGothic',
                'Noto Sans CJK KR',
                'DejaVu Sans'
            ]
        
        # 사용 가능한 폰트 찾기
        available_fonts = [f.name for f in fm.fontManager.ttflist]
        selected_font = None
        
        for font in font_candidates:
            if font in available_fonts:
                selected_font = font
                break
        
        if selected_font:
            plt.rcParams['font.family'] = selected_font
            print(f"✅ 한글 폰트 설정 완료: {selected_font}")
        else:
            # 폰트를 찾지 못한 경우 유니코드 설정
            plt.rcParams['font.family'] = 'DejaVu Sans'
            print("⚠️ 한글 폰트를 찾지 못했습니다. 기본 폰트를 사용합니다.")
            print("   한글이 깨질 수 있습니다. 나눔고딕 폰트 설치를 권장합니다.")
        
    except Exception as e:
        print(f"⚠️ 폰트 설정 중 오류 발생: {e}")
        print("   기본 설정을 사용합니다.")
    
    # 마이너스 기호 깨짐 방지
    plt.rcParams['axes.unicode_minus'] = False
    
    # 그래프 품질 설정
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 150


def setup_seaborn_korean():
    """
    seaborn에서도 한글이 잘 나오도록 설정합니다.
    """
    import seaborn as sns
    
    # seaborn 스타일 설정
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.1)
    
    # 한글 폰트 설정 (matplotlib 설정을 따라감)
    setup_korean_font()


def install_font_guide():
    """
    한글 폰트 설치 가이드를 출력합니다.
    """
    system = platform.system()
    
    print("📖 한글 폰트 설치 가이드")
    print("=" * 40)
    
    if system == 'Darwin':  # macOS
        print("""
🍎 macOS에서 나눔고딕 설치:

방법 1 - Homebrew 사용:
  brew tap homebrew/cask-fonts
  brew install font-nanum-gothic

방법 2 - 직접 다운로드:
  1. https://hangeul.naver.com/2017/nanum 접속
  2. 나눔고딕 다운로드
  3. 폰트 파일을 더블클릭하여 설치
        """)
        
    elif system == 'Windows':  # Windows
        print("""
🪟 Windows에서 나눔고딕 설치:

방법 1 - Microsoft Store:
  1. Microsoft Store에서 "나눔고딕" 검색
  2. 설치

방법 2 - 직접 다운로드:
  1. https://hangeul.naver.com/2017/nanum 접속
  2. 나눔고딕 다운로드
  3. 폰트 파일 우클릭 → 설치
        """)
        
    else:  # Linux
        print("""
🐧 Linux에서 나눔고딕 설치:

Ubuntu/Debian:
  sudo apt-get install fonts-nanum

CentOS/RHEL:
  sudo yum install naver-nanum-fonts

Arch Linux:
  sudo pacman -S ttf-nanum
        """)
    
    print("\n설치 후 Python을 재시작하세요! 🔄")


def test_korean_display():
    """
    한글 표시 테스트를 실행합니다.
    """
    setup_korean_font()
    
    # 간단한 테스트 그래프
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 테스트 데이터
    categories = ['어텐션', '멀티헤드', '포지셔널\n인코딩', '피드포워드', '트랜스포머']
    values = [85, 92, 78, 88, 95]
    
    bars = ax.bar(categories, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57'])
    
    # 한글 제목과 라벨
    ax.set_title('🎓 Transformer 구성 요소별 이해도', fontsize=16, pad=20)
    ax.set_xlabel('구성 요소', fontsize=12)
    ax.set_ylabel('이해도 (%)', fontsize=12)
    
    # 값 표시
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{value}%', ha='center', va='bottom', fontsize=10)
    
    # 격자 설정
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.show()
    
    print("✅ 한글 표시 테스트 완료!")
    print("   위 그래프에서 한글이 정상적으로 보이나요?")
    print("   □□□ 모양으로 나온다면 폰트 설치가 필요합니다.")


def get_available_korean_fonts():
    """
    시스템에 설치된 한글 폰트 목록을 반환합니다.
    """
    korean_fonts = []
    all_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 한글 폰트로 추정되는 폰트들
    korean_keywords = [
        'Gothic', 'Malgun', 'Nanum', 'Dotum', 'Gulim', 
        'Batang', 'Gungsuh', 'Apple SD', 'AppleGothic'
    ]
    
    for font in all_fonts:
        for keyword in korean_keywords:
            if keyword.lower() in font.lower():
                if font not in korean_fonts:
                    korean_fonts.append(font)
                break
    
    return sorted(korean_fonts)


def print_font_info():
    """
    현재 폰트 설정 정보를 출력합니다.
    """
    print("🔤 현재 폰트 설정 정보")
    print("=" * 30)
    print(f"기본 폰트 패밀리: {plt.rcParams['font.family']}")
    print(f"유니코드 마이너스: {plt.rcParams['axes.unicode_minus']}")
    
    korean_fonts = get_available_korean_fonts()
    print(f"\n📝 사용 가능한 한글 폰트 ({len(korean_fonts)}개):")
    for i, font in enumerate(korean_fonts, 1):
        print(f"  {i}. {font}")
    
    if not korean_fonts:
        print("  ⚠️ 한글 폰트가 발견되지 않았습니다.")
        print("     나눔고딕 설치를 권장합니다.")


if __name__ == "__main__":
    print("🎨 한글 폰트 설정 도구")
    print("=" * 30)
    
    # 폰트 정보 출력
    print_font_info()
    
    print("\n" + "="*30)
    
    # 폰트 설정
    setup_korean_font()
    
    print("\n" + "="*30)
    
    # 테스트 실행
    test_korean_display()
    
    print("\n" + "="*30)
    
    # 설치 가이드
    user_input = input("\n한글이 깨져서 나왔나요? (y/n): ").lower()
    if user_input in ['y', 'yes', '네', 'ㅇ']:
        install_font_guide()
