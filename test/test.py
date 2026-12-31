from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = init_chat_model("gpt-4o-mini")

# 1단계: 여행지 추천
recommend_prompt = ChatPromptTemplate.from_template(
    "다음 조건을 참고하여 여행지를 추천해주세요. 여러 여행지 후보 중 하나를 선택해야 합니다.: {criteria}"
)

# 2단계: 여행 일정 생성
schedule_prompt = ChatPromptTemplate.from_template(
    "방문할 여행지를 참고하여 여행 일정을 생성해주세요: {recommendation}"
)

# 3단계: 여행 예산 분석
budget_prompt = ChatPromptTemplate.from_template(
    "여행 일정을 참고하여 예상되는 비용을 설명해주세요: {schedule}"
)

# 4단계: 총 요약
summary_prompt = ChatPromptTemplate.from_template(
    """각 여행 정보를 바탕으로 총 요약을 해주세요:
추천 여행지: {recommendation}
여행 일정: {schedule}
여행 예산: {budget}
"""
)

# 각 단계별 체인은 독립적으로 정의
recommend_chain = recommend_prompt | llm | StrOutputParser()
schedule_chain = schedule_prompt | llm | StrOutputParser()
budget_chain = budget_prompt | llm | StrOutputParser()
summary_chain = summary_prompt | llm | StrOutputParser()

# assign()으로 이전 딕셔너리를 유지하면서 새 키(결과)를 계속 추가
full_chain = (
    RunnablePassthrough.assign(recommendation=recommend_chain)
    | RunnablePassthrough.assign(schedule=schedule_chain)
    | RunnablePassthrough.assign(budget=budget_chain)
    | summary_chain
)

result = full_chain.invoke({"criteria": "가족 여행, 자연 경관, 역사적인 장소"})
print(result)