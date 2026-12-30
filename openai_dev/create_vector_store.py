#Vector Store 생성 및 파일 등록  
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

# 1. Vector Store 생성
vector_store = client.vector_stores.create(
    name="CompanyPolicyStore"
)

print("Vector Store ID:", vector_store.id)

# 2. 파일 업로드 및 Vector Store 등록
with open("company_policy.txt", "rb") as f:

    file_batch = client.vector_stores.file_batches.upload_and_poll(
        vector_store_id=vector_store.id,
        files=[f]
    )

# 3. 파일 처리 상태 확인
print("처리 상태:", file_batch.status)
print("파일 처리 정보:", file_batch.file_counts)

# 4. Vector Store ID 출력
print("VECTOR_STORE_ID =", vector_store.id)


