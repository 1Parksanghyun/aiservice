from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

llm= init_chat_model("gpt-4o-mini")
# 세가지관점에서동시분석
positive_prompt= ChatPromptTemplate.from_template(
"{topic}의긍정적인측면3가지를설명하세요."
)

negative_prompt= ChatPromptTemplate.from_template(
"{topic}의부정적인측면3가지를설명하세요."
)
neutral_prompt= ChatPromptTemplate.from_template(
"{topic}에대한객관적인현황을설명하세요."
)
# 병렬체인구성
parallel_chain= RunnableParallel(
positive=positive_prompt | llm| StrOutputParser(),
negative=negative_prompt | llm| StrOutputParser(),
neutral=neutral_prompt | llm| StrOutputParser(),
)
# 실행(세체인이동시에실행됨)
results = parallel_chain.invoke({"topic": "원격근무"})
print("=== 긍정적측면===")
print(results["positive"])
print("\n=== 부정적측면===")
print(results["negative"])
print("\n=== 객관적현황===")
print(results["neutral"])