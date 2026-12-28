# -*- coding: utf-8 -*-
"""
[lab4] 문의 의도 분류기 - 구조화 출력
고객의 문의 : "지난주에 산 신발 아직도 안 왔는데 환불되나요?"
→ intent가 뭔지, 주문번호가 있는지, 급한 건인지 - 코드가 판단할 수 있는 JSON 필요.
"""
import os
from config import MODEL, get_client
import enum
from pydantic import BaseModel, Field, ValidationError
client = get_client()

# 1. 분류 라벨 체계 - 문의 유형 6종 + 기타
class Intent(str, enum.Enum):
    PRODUCT = "제품문의"
    ORDER = "주문배송조회"
    REFUND = "환불교환"
    MEMBERSHIP = "멤버십적립금"
    ACCOUNT = "계정결제"
    HUMAN = "상담원연결"
    OTHER = "기타"

class Urgency(str, enum.Enum):
    LOW = "낮음"
    NORMAL = "보통"
    HIGH = "높음"    

# 2. 응답 스키마를 Pydantic 모델로 정의
# 필드 설명(description)이 곧 모델에게 주는 지시입니다.
class IntentResult(BaseModel):
    intent: Intent = Field(description="문의의 핵심 의도 분류")
    urgency: Urgency = Field(description="처리 긴급도. 아래 [긴급도 기준]을 따른다")
    order_id: str | None = Field(
        default=None,
        description="문의에 포함된 주문번호 (HR로 시작). 없으면 null",
    )
    summary: str = Field(description="상담원이 한눈에 볼 수 있는 한 줄 요약 (한국어)")    

CLASSIFY_SYSTEM = """당신은 하루마켓 고객 문의 분류기입니다.
고객 문의를 읽고 지정된 JSON 스키마로만 답합니다.
- 사람을 직접 요구하면 상담원연결
- 환불/반품/교환 관련이면 주문 • 배송 이야기가 섞여 있어도 환불교환
- 하루클럽 등급 • 하루포인트 • 적립금 관련이면 멤버십적립금
- 주문 상태 • 배송 위치 • 배송지 변경 관련이면 주문배송조회
- 상품의 사양 • 재고 • 재입고 관련이면 제품문의
- 로그인 • 회원정보 • 결제 수단 • 결제 오류 관련이면 계정결제
- 판단이 어려우면 기타

[긴급도 기준]
- 높음: 배송 지연 • 결제 오류처럼 문제가 이미 생겼거나, 재촉하거나, 사람을 요구하는 문의
- 보통: 환불 • 교환 • 변경처럼 처리를 요청 또는 주문 현황을 묻는 문의
- 낮음: 상품 정보 • 이용 방법 • 정책을 단순히 묻는 문의
- 긴급도는 높은 순서를 우선시 하여 적용함"""


def classify(inquiry: str) -> IntentResult:
    """고객 문의 → IntentResult. 파싱 실패 시 ValidationError를 던진다."""
    response = client.responses.parse(
        model=MODEL,
        instructions=CLASSIFY_SYSTEM,
        input=inquiry,
        temperature=1.0,
        text_format=IntentResult,  # Pydantic 모델을 그대로 스키마로 전달
    )

    # response.output_parsed 에 Pydantic 인스턴스가 들어온다.
    if response.output_parsed is not None:
        return response.output_parsed

    # parsed가 비면(거절 응답, 토큰 초과 등) 원문 JSON을 직접 검증해 실패를 처리한다.
    return IntentResult.model_validate_json(response.output_text)




if __name__ == "__main__":
    test_inquiries = [
        "지난주에 산 운동화 아직도 안 왔는데 환불되나요?",
        "주문번호 HR20260701023 지금 어디쯤인가요? 내일까지 꼭 필요해요.",
        "무드등 밝기 조절이 되나요?",
        "카드 결제가 세 번이나 실패했어요. 빨리 해결해 주세요!",
        "됐고요. 사람 바꿔주세요.",
    ]

    for q in test_inquiries:
        try:
            r = classify(q)
            print(f"문의: {q}")
            print(
                f"   → intent={r.intent.value} / urgency={r.urgency.value} "
                f"/ order_id={r.order_id}"
            )
            print(f"   → 요약: {r.summary}\n")
        except ValidationError as e:
            # 스키마와 다른 JSON이 오면 여기서 잡는다 - 운영에서는 재시도 or 기타 처리
            print(f"문의: {q}\n   → [파싱 실패] {e}\n")
