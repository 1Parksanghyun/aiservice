# JSONL 파일 생성 및 Batch 작업 요청
#생성된 batch_input.jsonl 파일은 한 줄에 하나의 API 요청을 저장합니다.
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

MODEL = "gpt-5.6-luna"
INPUT_FILE = "batch_input.jsonl"

# ─────────────────────────────────────
# STEP 1. 고객 문의 데이터
# ─────────────────────────────────────
questions = [
    "주문한 상품은 언제 배송되나요?",
    "상품을 반품하고 싶습니다.",
    "신용카드 결제가 안 됩니다.",
    "상품의 재고가 있나요?",
    "배송비는 얼마인가요?",
    "주문을 취소하고 싶습니다.",
    "환불은 언제 처리되나요?",
    "회원 비밀번호를 변경하고 싶습니다."
]

instructions = """
당신은 쇼핑몰 고객 문의 분류 전문가입니다.

고객 문의를 다음 유형 중 하나로 분류하세요.

배송, 반품, 결제, 상품, 주문, 환불, 회원, 기타

분류 결과만 한 단어로 출력하세요.
"""

# ─────────────────────────────────────
# STEP 2. JSONL 파일 생성
# ─────────────────────────────────────
with open(INPUT_FILE, "w", encoding="utf-8") as f:

    for i, question in enumerate(questions, start=1):

        request = {
            "custom_id": f"request-{i:03d}",
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": MODEL,
                "instructions": instructions,
                "input": question,
                "max_output_tokens": 100
            }
        }

        f.write(
            json.dumps(request, ensure_ascii=False) + "\n"
        )

print("[JSONL 파일 생성 완료]")
print("파일명:", INPUT_FILE)
print("요청 건수:", len(questions))


# ─────────────────────────────────────
# STEP 3. Batch 입력 파일 업로드
# ─────────────────────────────────────
with open(INPUT_FILE, "rb") as f:

    batch_file = client.files.create(
        file=f,
        purpose="batch"
    )

print("\n[파일 업로드 완료]")
print("File ID:", batch_file.id)


# ─────────────────────────────────────
# STEP 4. Batch 작업 생성
# ─────────────────────────────────────
batch = client.batches.create(
    input_file_id=batch_file.id,
    endpoint="/v1/responses",
    completion_window="24h",
    metadata={
        "description": "고객 문의 자동 분류 실습"
    }
)

print("\n[Batch 작업 생성 완료]")
print("Batch ID:", batch.id)
print("Status:", batch.status)
print("Endpoint:", batch.endpoint)


# ─────────────────────────────────────
# STEP 5. Batch ID 저장
# ─────────────────────────────────────
with open("batch_id.txt", "w", encoding="utf-8") as f:
    f.write(batch.id)

print("\nBatch ID 저장 완료")