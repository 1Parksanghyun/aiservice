"""
-----------------------------------------------------------------------------------------------------
OpenAI Agents SDK에서 제공하는 WebSearchTool, FileSearchTool, CodeInterpreterTool은 OpenAI 서버에서 실행되는  Hosted Tool(호스팅 도구) 이다.
Hosted Tool은 별도의 검색 엔진이나 코드 실행 기능을 직접 구현하지 않고 Agent에 등록하여 사용할 수 있다.
------------------------------------------------------------------------------------------------------
FileSearchTool : Vector Store 기반 문서 검색
- OpenAI Vector Store에 저장된 문서를 검색하는 도구이다.
- 문서의 청킹, 임베딩, 인덱싱을 OpenAI에서 관리한다.
- 의미 기반 검색과 키워드 검색을 활용할 수 있다.

[FileSearchTool의 인수]
vector_store_ids	검색 대상 Vector Store ID 목록
max_num_results	최대 검색 결과 개수
include_search_results	검색 결과 원문 포함 여부
ranking_options	검색 결과 순위 관련 설정
filters	문서 메타데이터 기반 필터링
"""

#FileSearchTool 기반 Agent 구현  
import os
from dotenv import load_dotenv
load_dotenv()

from agents import Agent, Runner, FileSearchTool, ModelSettings


vector_store_id = os.getenv("VECTOR_STORE_ID")

# 1. 파일 검색 도구 생성
file_tool = FileSearchTool(
    vector_store_ids=[vector_store_id],
    max_num_results=3,
    include_search_results=True
)

# 2. Agent 생성
agent = Agent(
    name="PolicyAgent",
    model="gpt-4.1",
    instructions="""
    당신은 하루마켓 고객 상담원입니다.
    반드시 파일 검색 도구를 사용하세요.
    검색된 정책 문서의 내용을 근거로 답변하세요.
    문서에 없는 내용은 확인할 수 없다고 답변하세요.
    """,
    tools=[file_tool],
    model_settings=ModelSettings(
        tool_choice="required"
    )
)

# 3. Agent 실행
result = Runner.run_sync(
    agent,
    "단순 변심으로 반품하려고 합니다. "
    "반품 가능 기간과 배송비를 알려주세요."
)

# 4. 최종 응답 출력
print("\n[최종 응답]")
print(result.final_output)

# 5. 실제 문서 검색 결과 확인
print("\n[문서 검색 결과]")

for response in result.raw_responses:
    for item in response.output:
        if item.type == "file_search_call":
            print(item.model_dump_json(indent=2))

