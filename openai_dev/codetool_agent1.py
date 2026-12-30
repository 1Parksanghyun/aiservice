"""
-----------------------------------------------------------------------------------------------------
OpenAI Agents SDK에서 제공하는 WebSearchTool, FileSearchTool, CodeInterpreterTool은 OpenAI 서버에서 실행되는  Hosted Tool(호스팅 도구) 이다.
Hosted Tool은 별도의 검색 엔진이나 코드 실행 기능을 직접 구현하지 않고 Agent에 등록하여 사용할 수 있다.
------------------------------------------------------------------------------------------------------
CodeInterpreterTool : 격리된 환경에서 Python 코드 실행 데이터 분석, 통계, 시각화
- OpenAI에서 제공하는 격리된 컨테이너 환경에서 코드를 실행한다.
- 수치 계산, 통계 분석, CSV 데이터 처리, 시각화 등에 활용한다.
- 실행 환경에 파일을 전달하고 분석할 수 있다.
[CodeInterpreterTool 의 인수]
tool_config	      Code Interpreter 실행 환경 설정
type	          도구 유형인 code_interpreter 지정
container	      코드 실행 컨테이너 설정
container.type	  auto 지정 시 자동 컨테이너 관리
container.file_ids	컨테이너에서 사용할 파일 ID 목록

"""


from dotenv import load_dotenv
from agents import Agent, Runner, CodeInterpreterTool, ModelSettings

load_dotenv()

# 1. Code Interpreter 도구 생성
code_tool = CodeInterpreterTool(
    tool_config={
        "type": "code_interpreter",
        "container": {
            "type": "auto"
        }
    }
)

# 2. Agent 생성
agent = Agent(
    name="DataAnalysisAgent",
    model="gpt-5.6-luna",
    instructions="""
    당신은 데이터 분석 전문가입니다.
    수치 계산은 반드시 Code Interpreter를 사용하세요.
    Python 코드를 실행하여 분석 결과를 구하세요.
    실행한 코드와 분석 결과를 설명하세요.
    """,
    tools=[code_tool],
    model_settings=ModelSettings(
        tool_choice="required"
    )
)

# 3. 분석 요청
question = """
다음 시험 점수를 분석해주세요.

scores = [75, 82, 90, 68, 95, 88, 76, 92, 85, 79]

다음 항목을 Python 코드로 계산하세요.

1. 평균
2. 중앙값
3. 최댓값
4. 최솟값
5. 모집단 표준편차
6. 80점 이상인 학생 수
"""

# 4. Agent 실행
result = Runner.run_sync(agent, question)

print("\n[최종 분석 결과]")
print(result.final_output)

# 5. 실제 Code Interpreter 호출 확인
print("\n[Code Interpreter 실행 정보]")

for response in result.raw_responses:
    for item in response.output:
        if item.type == "code_interpreter_call":
            print(item.model_dump_json(indent=2))
