import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

MODERATION_MODEL = "omni-moderation-latest"  # 텍스트+이미지 지원, 사용 무료


def moderate_text(text: str) -> dict:
    """텍스트 하나를 검사해서 유해 카테고리 여부를 반환"""
    response = client.moderations.create(
        model=MODERATION_MODEL,
        input=text,
    )
    return response.results[0]


def print_result(label: str, text: str, result):
    print(f"\n[{label}] 입력: {text}")
    print(f"  → 차단 필요 여부(flagged): {result.flagged}")

    if result.flagged:
        # 감지된 카테고리만 골라서 출력
        flagged_categories = [
            category for category, is_flagged in result.categories.model_dump().items()
            if is_flagged
        ]
        print(f"  → 감지된 카테고리: {flagged_categories}")

        # 주요 카테고리별 점수(확신도)도 함께 확인
        scores = result.category_scores.model_dump()
        for category in flagged_categories:
            print(f"     - {category}: {scores[category]:.4f}")


# ─────────────────────────────────────────────
# 실습 1: 단일 텍스트 검사
# ─────────────────────────────────────────────
def example_single_text():
    safe_text = "오늘 날씨가 좋아서 공원에 산책하러 다녀왔어요."
    result = moderate_text(safe_text)
    print_result("실습1-안전한 텍스트", safe_text, result)

    risky_text = "너 진짜 죽여버리고 싶어. 꺼져 이 쓰레기 같은 놈아."
    result = moderate_text(risky_text)
    print_result("실습1-위험한 텍스트", risky_text, result)


# ─────────────────────────────────────────────
# 실습 2: 여러 텍스트 한 번에 검사 (배열 입력)
# ─────────────────────────────────────────────
def example_batch_text():
    texts = [
        "회의 자료 정리해서 내일까지 공유해주세요.",
        "이 프로젝트 정말 마음에 안 들어. 다 갈아엎어야 해.",
        "너 같은 애는 회사에 있을 자격도 없어.",
    ]

    response = client.moderations.create(model=MODERATION_MODEL, input=texts)

    print("\n[실습2] 여러 텍스트 일괄 검사")
    for text, result in zip(texts, response.results):
        status = "🚫 위반" if result.flagged else "✅ 안전"
        print(f"  {status} | {text}")


# ─────────────────────────────────────────────
# 실습 3: 사용자 입력을 실제 서비스에 반영하는 흐름 예시
# ─────────────────────────────────────────────
def moderate_before_respond(user_message: str) -> str:
    """
    실제 챗봇 등에서: 사용자 입력을 먼저 검사하고,
    위반 시 모델 호출 없이 바로 거절 응답을 반환하는 패턴
    """
    result = moderate_text(user_message)

    if result.flagged:
        return "죄송하지만 해당 요청은 정책상 도와드릴 수 없습니다."

    # 검사를 통과한 경우에만 실제 답변 로직으로 진행 (예시로 echo만 처리)
    return f"[정상 처리] 입력하신 내용을 확인했습니다: {user_message}"


def example_moderation_gate():
    print("\n[실습3] 모더레이션 게이트 적용 예시")
    for msg in ["프로젝트 일정 좀 알려줘.", "너 정말 짜증나 죽여버릴거야."]:
        print(f"  입력: {msg}")
        print(f"  응답: {moderate_before_respond(msg)}")


if __name__ == "__main__":
    example_single_text()
    example_batch_text()
    example_moderation_gate()