
# -*- coding: utf-8 -*-
"""[lab09] ReAct Loop — openai-agents 버전

문제 상황: "지금 배송중인 제 주문들 전부, 택배사·송장번호를 알려주세요."
  한 번의 도구 호출로는 못 푼다.
  ① 내 주문 목록 조회 → ② 배송중인 주문 고르기 → ③ 주문마다 상세 조회 → ④ 정리해서 답변
  ③에서 어떤 주문번호를 조회할지는 ①의 결과를 봐야 알 수 있다.
  모델이 결과를 보고 '다음에 뭘 할지'를 반복해서 정해야 한다 = 에이전트 루프(Agent Loop).

ReAct 패턴: Thought(생각) → Action(도구 호출) → Observation(결과 관찰) 반복.

직접 구현했던 반복문은 openai-agents 의 Runner 가 대신 돌려 준다.
  - 모델 호출 → 도구 호출이 있으면 실행 → 결과를 대화에 추가 → 다시 모델 호출
  - 도구 호출이 없으면 최종 답변으로 보고 종료
  - 반복 상한은 max_turns 로 정하고, 넘으면 MaxTurnsExceeded 예외가 발생한다
이 파일은 run_streamed 의 이벤트로 Action / Observation 을 하나씩 관찰한다.


실행: python lab_react_loop.py
"""

import asyncio
import json

from agents import Agent, ModelSettings, Runner
from agents.exceptions import MaxTurnsExceeded

from config import MODEL
from haru_tools import CustomerSession, as_agent_tools, make_tools

session = CustomerSession("C003")
tools = make_tools(session)          # 일반 함수 dict (폴백에서 직접 호출하려고 보관)

SYSTEM = """당신은 하루마켓 고객지원 상담원 '하루'입니다.
복잡한 문의는 도구를 여러 번 사용해 단계적으로 해결합니다.
- 주문번호를 모르면 먼저 get_my_orders 로 주문을 찾습니다.
- 반드시 도구로 조회한 데이터로만 답합니다.
- 필요한 조회를 모두 마친 뒤에 최종 답변을 합니다. 존댓말."""

agent = Agent(
    name="하루",
    instructions=SYSTEM,
    model=MODEL,
    model_settings=ModelSettings(temperature=1.0),
    tools=as_agent_tools(tools),
)


def _short(value, limit: int = 80) -> str:
    """Observation 출력이 길어지지 않도록 줄인다."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


async def react_loop(question: str, max_steps: int = 8) -> str:
    """ReAct 루프를 Runner 로 실행하고, 매 단계를 이벤트로 관찰한다.

    max_steps 는 모델 호출 횟수의 상한이다 (max_turns).
    스트리밍 이벤트:
      tool_called              → Action: 모델이 요청한 도구 호출
      tool_output              → Observation: 도구 실행 결과
      message_output_created   → 도구 호출 없이 나온 최종 답변 (루프 종료)
    도구가 실패하면 SDK 가 오류 메시지를 결과로 만들어 모델에 돌려주므로,
    '도구 실패도 Observation 으로 전달'하는 동작은 기본으로 보장된다.
    """

    result = Runner.run_streamed(agent, question, max_turns=max_steps)

    step = 0
    last_event = None

    try:
        async for event in result.stream_events():

            if event.type != "run_item_stream_event":
                continue

            if event.name == "tool_called":
                # 도구 결과를 받은 뒤 다시 나온 호출이면 새 스텝(= 모델 재호출)
                if last_event != "tool_called":
                    step += 1

                raw = event.item.raw_item
                name = getattr(raw, "name", "?")

                try:
                    args = json.loads(getattr(raw, "arguments", "{}") or "{}")
                except json.JSONDecodeError:
                    args = {}

                print(f"  [step {step}] Action: {name}({args})")

            elif event.name == "tool_output":
                print(f"  [step {step}] Observation: {_short(event.item.output)}")

            elif event.name == "message_output_created":
                print(f"  [step {step + 1}] 최종 답변 생성 → 루프 종료")

            last_event = event.name

    except MaxTurnsExceeded:
        # 스텝 상한 도달 — 넘기겠다고 말만 하지 않고,
        # 실제로 티켓을 접수한 뒤 번호를 안내한다
        ticket = tools["create_ticket"](
            category="기타",
            urgency="보통",
            summary=f"자동 처리 스텝 초과 문의: {question[:50]}",
        )

        return (
            f"문의가 복잡해 상담원 확인이 필요합니다. "
            f"티켓({ticket['ticket_id']})으로 접수해 드렸어요."
        )

    return str(result.final_output or "").strip()


if __name__ == "__main__":

    # 여러 스텝을 강제하는 질문: 주문 목록에는 송장번호가 없다.
    # → 목록 조회 후, 배송중인 주문들을 하나씩 상세 조회해야 답할 수 있다.

    q = "지금 배송중인 제 주문들 전부, 상품명이랑 택배사·송장번호를 정리해서 알려주세요. 내가 주문한 상품들의 남은 재고만 알려주세요"

    print(f"고객: {q}\n")

    answer = asyncio.run(react_loop(q))

    print(f"\n하루: {answer}")



