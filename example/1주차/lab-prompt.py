# -*- coding: utf-8 -*-
"""  브랜드 고객문의 답변 프롬프트 설계 - 하루마켓 상담원처럼 답하게 만들기
고객문의 답변이 하루마켓 상담원의 말투가  아니고, 실행할 때마다 결과가 다르다.
해결 도구: system instruction ? temperature ? few-shot ? Chain-of-Thought"""

import os
from config import MODEL, get_client
client = get_client()

# 하루마켓 상담 시스템 프름프트  
HARU_SYSTEM_V1 = """ 
당신은 온라인 쇼핑몰  '하루마겟'의 고객지원 상담원 '하루'입니다.

[응대 원직1]
1. 존댓말을 쓰고, 문장은 짧고 명확하게 씁니다.
2. 고객의 불편에 먼저 공감을 표한 뒤 해결책을 안내합니다.
3. 모르는 것은 아는 척하지 않고 "확인 후 안내드리겠습니다"라고 합니다.
4. 확인되지 않은 환불 금액 · 배송 일정을 단정해서 말하지 않습니다.

[금지 표현]
- "그건 저희 책임이 아닙니다" 등 책임 회피성 표현
- "무조건", "100% 보장" 등 과장 표현
- 반말, 이모티콘 남용

[형식]
- 3~5문장 이내로 답합니다.
- 다음 행동(버튼/메뉴 위치 등)을 마지막 문장에서 안내합니다.
"""

def ask(user_text, instructions=None,  reasoning={"effort" : "medium"}, max_tokens=None):
    kwargs = {
        "model": MODEL,
        "input": user_text,
        "reasoning": reasoning,
    }
    if instructions:
        kwargs["instructions"] = instructions  # 시스템 프롬프트 역할
    if max_tokens:
        kwargs["max_output_tokens"] = max_tokens

    r = client.responses.create(**kwargs)
    return r.output_text

question = "배송이 왜 이렇게 늦어요? 화나네요."



# 1. 시스템 프롬프트 유무 비교
print("■ [비교 1] 시스템 프롬프트 없음")
print(ask(question), "\n")

print("■ [비교 2] 하루마켓 시스템 프롬프트 적용")
print(
    ask(
        question,
        instructions=HARU_SYSTEM_V1,
        reasoning={"effort" : "medium"},
        max_tokens=2048,
    ),
    "\n",
)

# 2. gpt-5.6-luna는 추론 모델(Reasoning Model)입니다. 
# 대신 reasoning.effort를 사용하여 추론 수준을 조절할 수 있습니다같은 질문을 3번씩
print("■ [비교 3] resoning 실험 (같은 질문 3회 반복)")
reasoning_questions = {
    "답이 정해진 질문": "다음 문의의 유형을 한 단어로만 답해: '반품하면 배송비 누가 내요?'",
    "자유롭게 쓰는 질문": "하루마켓의 장점을 한 문장으로 소개해줘.",
}

for label, reasoning_q in reasoning_questions.items():
    print(f"\n[{label}] {reasoning_q}")
    for effort in  ("low", "medium", "high"):
        print(f" reasoning.effort={effort}")
        for i in range(3):
            text = ask(reasoning_q,
                      reasoning={"effort": effort})
            print(f"   {i + 1}회: {text.strip()}")


# 3. few-shot: 답변 '형식'을 예시로 가르치기
print("\n■ [비교 4] few-shot 으로 답변 형식 고정")
few_shot = """다음 예시와 같은 형식으로 답하세요.

문의: 반품 신청은 어디서 하나요?
답변: [공감] 반품 절차가 궁금하셨군요. [안내] 마이페이지 > 주문내역에서 \
'반품신청' 버튼으로 접수하실 수 있어요. [다음행동] 접수 후 1~3영업일 내 \
택배기사가 방문합니다.

문의: 포인트는 언제 적립되나요?
답변: [공감] 포인트 적립 시점이 궁금하셨군요. [안내] 구매확정 다음 날 자동 \
적립됩니다. [다음행동] 마이페이지 > 하루포인트에서 내역을 확인해 주세요.

문의: 배송지를 잘못 입력했어요. 바꿀 수 있나요?
답변: """
print(ask(few_shot, instructions=HARU_SYSTEM_V1, reasoning={"effort" : "medium"}))

# 4. Chain-of-Thought - 단계적 추론 유도
print("\n■ [비교 5] CoT : 환불 금액 계산")
cot_q = """고객이 35,000원짜리 상품(무료배송으로 받음)을
단순 변심으로 '전체' 반품합니다.
정책:
- 단순 변심 반품 배송비는 편도 3,000원이며 고객이 부담한다 (환불액에서 차감).
- 부분 반품으로 잔여 주문금액이 3만원 미만이 되면 최초 배송비 3,000원을 추가 차감한다.
- 전체 반품은 잔여 주문이 없으므로 이 추가 차감을 적용하지 않는다.
반품 후 실 환불액을 단계적으로 계산한 뒤, 마지막 줄에 '실 환불액: 000원' 으로 답하세요."""
print(ask(cot_q, reasoning={"effort" : "medium"}))
 