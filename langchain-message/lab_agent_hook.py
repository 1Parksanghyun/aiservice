"""
# AgentHooks 클래스 
- 특정 에이전트의 Lifecycle Event를 처리하는 클래스 .
- AgentHooks 클래스를 상속받아 필요한 콜백 메서드를 재정의한다.
- 에이전트 생성 시 hooks 매개변수에 Hook 객체를 등록한다.
- 에이전트 시작, 종료, LLM 호출, Tool 호출, Handoff 등의 이벤트를 처리할 수 있다.
- 개별 에이전트의 실행 로그, 성능 측정, 감사 기록 등에 활용한다.
Hook 메서드는 비동기 콜백이므로 async def로 재정의한다.

#AgentHooks의 콜백 메서드
on_start()	에이전트 활성화 시
on_end()	에이전트의 최종 출력 생성 시
on_llm_start()	LLM 호출 전
on_llm_end()	LLM 호출 후
on_tool_start()	Tool 호출 전
on_tool_end()	Tool 호출 후
on_handoff()	해당 에이전트에서 다른 에이전트로 제어권 전달 시

# Tool을  호출하는 경우의   이벤트 발생 순서
on_start() → on_llm_start() → on_llm_end() → on_tool_start() → Tool실행 → on_tool_end() → on_llm_start() → on_llm_end() → on_end()
"""
#특정 에이전트의 실행 과정에서 발생하는 이벤트를 출력하고 Tool 실행 시간을 측정
import time
from dotenv import load_dotenv

from agents import (
    Agent,
    Runner,
    AgentHooks,
    function_tool
)

load_dotenv()


# 1. AgentHooks 상속
class MyAgentHooks(AgentHooks):

    def __init__(self):
        self.start_time = 0
        self.tool_times = {}
        self.tool_logs = []

    async def on_start(self, context, agent):
        self.start_time = time.perf_counter()

        print(f"[Agent 시작] {agent.name}")

    async def on_end(self, context, agent, output):
        elapsed = time.perf_counter() - self.start_time

        print(f"[Agent 종료] {agent.name}")
        print(f"[전체 실행 시간] {elapsed:.3f}초")
        print(f"[도구 기록] {self.tool_logs}")

    async def on_tool_start(self, context, agent, tool):
        key = context.tool_call_id
        self.tool_times[key] = time.perf_counter()
        self.tool_logs.append({
            "tool_name": tool.name,
            "status": "started",
            "time": self.tool_times[key],
        })

        print(f"[Tool 시작] {tool.name}")

    async def on_tool_end(
        self, context, agent, tool, result
    ):
        key = context.tool_call_id

        start = self.tool_times.pop(
            key, time.perf_counter()
        )

        elapsed = time.perf_counter() - start

        self.tool_logs.append({
            "tool_name": tool.name,
            "status": "completed",
            "time": time.perf_counter(),
        })

        print(f"[Tool 종료] {tool.name}")
        print(f"[Tool 결과] {result}")
        print(f"[Tool 실행 시간] {elapsed:.3f}초")


# 2. Tool 정의
@function_tool
def calculate_price(
    price: int,
    quantity: int
) -> int:
    """상품의 가격과 수량을 이용하여 총액을 계산합니다."""

    return price * quantity


# 3. 에이전트에 Hook 등록
agent = Agent(
    name="Calculator Agent",
    model="gpt-4o-mini",
    instructions="""
    상품의 총액을 계산하는 에이전트입니다.
    반드시 calculate_price 도구를 사용하세요.
    """,
    tools=[calculate_price],
    hooks=MyAgentHooks()
)


# 4. 에이전트 실행
result = Runner.run_sync(
    agent,
    "15000원 상품 3개의 총액을 계산해주세요."
)

print("최종 응답:", result.final_output)