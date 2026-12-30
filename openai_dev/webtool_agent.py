"""
-----------------------------------------------------------------------------------------------------
OpenAI Agents SDK에서 제공하는 WebSearchTool, FileSearchTool, CodeInterpreterTool은 OpenAI 서버에서 실행되는  Hosted Tool(호스팅 도구) 이다.
Hosted Tool은 별도의 검색 엔진이나 코드 실행 기능을 직접 구현하지 않고 Agent에 등록하여 사용할 수 있다.
------------------------------------------------------------------------------------------------------
WebSearchTool : 최신 뉴스, 기술 정보 검색
[WebSearchTool 의 인수]
search_context_size	검색 컨텍스트 크기: low, medium, high
user_location	사용자 지역 기반 검색 설정
filters	검색 대상 도메인 제한
external_web_access	외부 웹 접근 허용 여부

"""
from dotenv import load_dotenv
from agents import Agent, Runner, WebSearchTool, ModelSettings

load_dotenv()

# 1. 웹 검색 도구 생성
web_tool = WebSearchTool(
    search_context_size="medium"
)

# 2. Agent 생성
agent = Agent(
    name="WebSearchAgent",
    model="gpt-5.6-luna",
    instructions="""
    당신은 IT 기술 정보 검색 전문가입니다.
    반드시 웹 검색 도구를 사용하세요.
    검색 결과를 기반으로 핵심 내용을 요약하세요.
    답변에 정보의 출처와 URL을 포함하세요.
    """,
    tools=[web_tool],
    model_settings=ModelSettings(
        tool_choice="required"
    )
)

# 3. Agent 실행
result = Runner.run_sync(
    agent,
    "PostgreSQL 최신 정식 버전과 주요 신규 기능을 알려주세요."
)

# 4. 최종 응답 출력
print("\n[최종 응답]")
print(result.final_output)

# 5. 실행된 항목 확인
print("\n[실행 항목]")
for item in result.new_items:
    print(item.type)



"""
#WebSearchTool의 설정을 변경하여 검색 결과를 비교.
web_tool = WebSearchTool(
    search_context_size="high",
    user_location={
        "type": "approximate",
        "country": "KR",
        "city": "Seoul",
        "timezone": "Asia/Seoul"
    }
)
"""