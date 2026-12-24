from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
vector_store = client.vector_stores.create(
    name="회사 기술문서"
)

print(vector_store.id)
print(vector_store.name)

results = client.vector_stores.search(
    vector_store_id=vector_store.id,
    query="회사 기술문서에 대한 질문",
    max_num_results=10,
    rewrite_query=True
)

for result in results.data:
    print(result)