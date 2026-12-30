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
tool_config	Code Interpreter 실행 환경 설정
type	도구 유형인 code_interpreter 지정
container	코드 실행 컨테이너 설정
container.type	auto 지정 시 자동 컨테이너 관리
container.file_ids	컨테이너에서 사용할 파일 ID 목록
"""
from dotenv import load_dotenv
from openai import OpenAI
from agents import Agent, Runner, CodeInterpreterTool, ModelSettings

load_dotenv()

client = OpenAI()

# 1. CSV 파일 업로드
with open("sales.csv", "rb") as f:
    uploaded_file = client.files.create(
        file=f,
        purpose="user_data"
    )

print("File ID:", uploaded_file.id)

# 2. CSV 파일을 Code Interpreter에 전달
code_tool = CodeInterpreterTool(
    tool_config={
        "type": "code_interpreter",
        "container": {
            "type": "auto",
            "file_ids": [uploaded_file.id]
        }
    }
)

# 3. Agent 생성
agent = Agent(
    name="SalesAnalysisAgent",
    model="gpt-5.6-luna",
    instructions="""
    당신은 매출 데이터 분석 전문가입니다.
    업로드된 CSV 파일을 pandas로 읽으세요.
    반드시 Python 코드를 실행하여 분석하세요.
    분석 결과는 표 형태로 출력하세요.
    """,
    tools=[code_tool],
    model_settings=ModelSettings(
        tool_choice="required"
    )
)

# 4. 데이터 분석 요청
question = """
sales.csv 파일을 분석해주세요.

1. 매출액 컬럼 생성 (quantity * price)
2. 월별 총매출액
3. 상품별 총매출액
4. 전체 매출액
5. 매출액이 가장 높은 월
6. 월별 매출 증가율
"""

# 5. Agent 실행
result = Runner.run_sync(agent, question)

print("\n[매출 분석 결과]")
print(result.final_output)