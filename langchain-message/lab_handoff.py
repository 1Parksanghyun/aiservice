"""  
# Handoff 클래스 (Routing패턴)
- 현재 에이전트의 작업 및 제어권을 다른 전문 에이전트에게 전달하는 클래스
- LLM이 사용자 요청을 분석하여 적절한 에이전트로 작업을 전달
- LLM에는 Handoff가 하나의 호출 가능한 Tool로 제공된다.
- handoff() 함수를 사용하여 Handoff 객체를 생성하고 세부 동작을 설정할 수 있다.
- 제어권을 전달받은 에이전트가 이후 작업을 수행하고 최종 응답을 생성한다.
#handoff() 함수의 주요 매개변수
agent	제어권을 전달받을 에이전트
tool_name_override	Handoff Tool 이름 지정
tool_description_override	Handoff Tool의 기능 설명
on_handoff	작업 전달 시 실행할 콜백 함수
input_type	작업 전달 시 사용할 구조화된 인수의 타입
input_filter	다음 에이전트에 전달할 입력 데이터 필터링
is_enabled	Handoff 활성화 여부
"""
#사용자 문의 유형에 따라 주문 상담 에이전트 또는 환불 상담 에이전트로 작업을 전달 실습 코드
 
from dotenv import load_dotenv
from agents import Agent, Runner, Handoff, handoff

load_dotenv()


# 1. 주문 전문 에이전트
order_agent = Agent(
    name="Order Agent",
    model="gpt-4o-mini",
    instructions="당신은 주문 및 배송 전문 상담원입니다.",
    handoff_description="주문 및 배송 관련 문의 처리"
)


# 2. 환불 전문 에이전트
refund_agent = Agent(
    name="Refund Agent",
    model="gpt-4o-mini",
    instructions="당신은 취소 및 환불 전문 상담원입니다.",
    handoff_description="취소 및 환불 관련 문의 처리"
)


# 3. Handoff 콜백 함수
def on_refund_handoff(context):
    print("[Handoff] 환불 에이전트로 작업 전달")


def on_order_handoff(context):
    print("[Handoff] 주문 에이전트로 작업 전달")

    
# 4. Handoff 객체 생성
refund_handoff: Handoff = handoff(
    agent=refund_agent,
    tool_name_override="transfer_to_refund",
    tool_description_override="환불 관련 문의를 전달합니다.",
    on_handoff=on_refund_handoff
)

order_handoff: Handoff = handoff(
    agent=order_agent,
    tool_name_override="transfer_to_order",
    tool_description_override="주문 및 배송 관련 문의를 전달합니다.",
    on_handoff=on_order_handoff
)


# 5. 문의 분류 에이전트
triage_agent = Agent(
    name="Triage Agent",
    model="gpt-4o-mini",
    instructions="""
    사용자의 문의를 분석하세요.
    주문 및 배송 문의는 Order Agent로 전달하세요.
    취소 및 환불 문의는 Refund Agent로 전달하세요.
    전문 상담 요청에는 직접 답변하지 마세요.
    """,
    handoffs=[
        order_handoff,
        refund_handoff
    ]
)


# 6. 에이전트 실행
result = Runner.run_sync(
    triage_agent,
    "새로운 상품을 주문하고 싶습니다."
)

print("최종 에이전트:", result.last_agent.name)
print("최종 응답:", result.final_output)