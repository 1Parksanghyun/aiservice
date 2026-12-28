from dotenv import load_dotenv
load_dotenv()  # 반드시 Agent 실행 전에 호출

from agents import Agent, Runner, function_tool

# 1. @function_tool 데코레이터로 툴 정의
@function_tool
def get_weather(city: str) -> str:
    """특정 도시의 현재 날씨를 조회합니다.

    Args:
        city: 날씨를 조회할 도시 이름 (예: 서울, 청주)
    """
    # 실제 로직 (예시)
    return f"{city}의 현재 날씨는 맑고 22도입니다."

@function_tool
def get_humidity(city: str) -> str:
    """특정 도시의 현재 습도를 조회합니다.

    Args:
        city: 날씨를 조회할 도시 이름 (예: 서울, 청주)
    """
    # 실제 로직 (예시)
    return f"{city}의 현재 습도는 60%입니다."

# 2. 에이전트에 툴 등록
weather_agent = Agent(
    name="날씨 도우미",
    instructions="사용자의 질문에 친절하게 답하고, 날씨 질문에는 get_weather 툴을 사용하세요.",
    tools=[get_weather],
)

humidity_agent = Agent(
    name="습도 도우미",
    instructions="사용자의 질문에 친절하게 답하고, 습도 질문에는 get_humidity 툴을 사용하세요.",
    tools=[get_humidity],
)

super_agent = Agent(
    name="요청 분류",
    instructions="사용자의 질문에 친절하게 답하고, 사용자의 질문에 맞는 agent에게 전달하세요. 여러 agent를 호출해야 하는 경우, 순차적으로 호출하고 최종 답변을 생성하세요.",
    tools=[weather_agent.as_tool(
        tool_name="get_weather",
        tool_description="특정 도시의 현재 날씨를 조회하는 agent를 호출합니다..",
    ), 
    humidity_agent.as_tool(
        tool_name="get_humidity",
        tool_description="특정 도시의 현재 습도를 조회하는 agent를 호출합니다.",
    )],
)

# 3. 실행 (Runner가 툴 호출 -> 결과 전달 -> 최종 답변까지 자동 처리)
result = Runner.run_sync(super_agent, "청주 습도와 날씨는 어때?")
print("====== 결과 ======")
print(result.final_output)
print("====== 도구 호출 ======")
print(result.new_items)  # 각 툴 호출 결과 확인