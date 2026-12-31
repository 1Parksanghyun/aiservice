""" 
# RunHooks 클래스
- 하나의 Runner 실행 과정 전체에서 발생하는 Lifecycle Event를 처리한다.
- 여러 에이전트가 Handoff를 통해 작업을 수행하는 경우에도 이벤트를 추적할 수 있다.
- RunHooks 클래스를 상속받아 필요한 콜백 메서드를 재정의한다.
- Runner.run() 또는 Runner.run_sync()의 hooks 매개변수에 등록한다.
- 멀티 에이전트 실행 경로 추적, 중앙 로그 관리, API 사용량 모니터링 등에 활용한다
# RunHooks  콜백 메서드
on_agent_start()	에이전트 활성화 시
on_agent_end()	에이전트의 최종 출력 생성 시
on_llm_start()	LLM 호출 전
on_llm_end()	LLM 호출 후
on_tool_start()	Tool 호출 전
on_tool_end()	Tool 호출 후
on_handoff()	에이전트 간 제어권 전달 시
#문의 분류 에이전트에서 전문 에이전트로 작업이 전달되는 과정과 Tool 호출을 추적 실습
"""
from dotenv import load_dotenv

from agents import (
    Agent,
    Runner,
    RunHooks,
    function_tool
)

load_dotenv()


# 1. 전체 실행 모니터링 Hook
class MyRunHooks(RunHooks):

    def __init__(self):
        self.agent_count = 0
        self.handoff_count = 0
        self.tool_count = 0
        self.agent_logs = []

    async def on_agent_start(self, context, agent):
        self.agent_count += 1

        self.agent_logs.append({
            "start": agent.name
        })

        print(f"[Agent 시작] {agent.name}")

    async def on_agent_end(
        self, context, agent, output
    ):
        self.agent_logs.append({
            "end": agent.name
        })
        
        print(f"[Agent 종료] {agent.name}")

    async def on_handoff(
        self, context, from_agent, to_agent
    ):
        self.handoff_count += 1

        print(
            f"[Handoff] {from_agent.name}"
            f" -> {to_agent.name}"
        )

    async def on_tool_start(
        self, context, agent, tool
    ):
        self.tool_count += 1

        print(
            f"[Tool 시작] "
            f"{agent.name} : {tool.name}"
        )

    async def on_tool_end(
        self, context, agent, tool, result
    ):
        print(f"[Tool 종료] {tool.name}")
        print(f"[Tool 결과] {result}")


# 2. 배송 상태 조회 Tool
@function_tool
def get_delivery_status(order_id: str) -> str:
    """주문번호를 이용하여 배송 상태를 조회합니다."""

    delivery_data = {
        "ORD1001": "배송 중",
        "ORD1002": "배송 완료",
        "ORD1003": "상품 준비 중"
    }

    return delivery_data.get(
        order_id,
        "주문 정보가 없습니다."
    )


# 3. 배송 전문 에이전트
delivery_agent = Agent(
    name="Delivery Agent",
    model="gpt-4o-mini",
    instructions="""
    배송 상태를 안내하는 전문 에이전트입니다.
    반드시 get_delivery_status 도구를 사용하세요.
    """,
    tools=[get_delivery_status]
)


# 4. 환불 전문 에이전트
refund_agent = Agent(
    name="Refund Agent",
    model="gpt-4o-mini",
    instructions="환불 절차를 안내하는 전문 에이전트입니다."
)


# 5. 문의 분류 에이전트
triage_agent = Agent(
    name="Triage Agent",
    model="gpt-4o-mini",
    instructions="""
    사용자 문의를 분류하세요.
    배송 문의는 Delivery Agent로 전달하세요.
    환불 문의는 Refund Agent로 전달하세요.
    직접 답변하지 말고 전문 에이전트에게 전달하세요.
    """,
    handoffs=[delivery_agent, refund_agent]
)


# 6. RunHooks 객체 생성
run_hooks = MyRunHooks()


# 7. Runner에 Hook 등록
result = Runner.run_sync(
    triage_agent,
    "ORD1001 주문의 배송 상태를 알려주세요.",
    hooks=run_hooks
)


# 8. 실행 결과 및 통계 출력
print("\n===== 최종 응답 =====")
print(result.final_output)

print("\n===== 실행 통계 =====")
print("Agent 활성화 횟수:", run_hooks.agent_count)
print("Handoff 횟수:", run_hooks.handoff_count)
print("Tool 호출 횟수:", run_hooks.tool_count)

usage = result.context_wrapper.usage

print("API 요청 횟수:", usage.requests)
print("전체 토큰:", usage.total_tokens)
print("에이전트 로그:", run_hooks.agent_logs)