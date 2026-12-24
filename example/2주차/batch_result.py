#Batch 결과 다운로드 및 분석
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

# ─────────────────────────────────────
# STEP 1. Batch ID 읽기
# ─────────────────────────────────────
with open("batch_id.txt", "r", encoding="utf-8") as f:
    batch_id = f.read().strip()

batch = client.batches.retrieve(batch_id)

print("Batch ID:", batch.id)
print("Status:", batch.status)

if batch.status not in (
    "completed", "expired", "cancelled", "failed"
):
    print("Batch 작업이 아직 종료되지 않았습니다.")
    raise SystemExit


# ─────────────────────────────────────
# STEP 2. 오류 파일 다운로드
# ─────────────────────────────────────
if batch.error_file_id:

    error_content = client.files.content(
        batch.error_file_id
    ).text

    with open("batch_error.jsonl", "w",
              encoding="utf-8") as f:
        f.write(error_content)

    print("오류 파일 저장 완료")


# ─────────────────────────────────────
# STEP 3. 결과 파일 다운로드
# ─────────────────────────────────────
if not batch.output_file_id:
    print("다운로드할 결과 파일이 없습니다.")
    raise SystemExit

output_content = client.files.content(
    batch.output_file_id
).text

with open("batch_output.jsonl", "w",
          encoding="utf-8") as f:

    f.write(output_content)

print("결과 파일 다운로드 완료")


# ─────────────────────────────────────
# STEP 4. 원본 요청 데이터 읽기
# ─────────────────────────────────────
questions = {}

with open("batch_input.jsonl", "r",
          encoding="utf-8") as f:

    for line in f:
        request = json.loads(line)

        questions[request["custom_id"]] = (
            request["body"]["input"]
        )


# ─────────────────────────────────────
# STEP 5. 결과 데이터 분석
# ─────────────────────────────────────
results = []

with open("batch_output.jsonl", "r",
          encoding="utf-8") as f:

    for line in f:

        result = json.loads(line)

        custom_id = result["custom_id"]
        response = result.get("response") or {}

        if result.get("error") or \
                response.get("status_code") != 200:

            print("처리 실패:", custom_id)
            continue

        body = response["body"]

        # Responses API 응답 완료 여부 확인
        if body.get("status") != "completed":
            print("미완료 응답:", custom_id)
            continue

        # Responses API의 텍스트 추출
        texts = []

        for item in body.get("output", []):

            if item["type"] == "message":

                for content in item.get("content", []):

                    if content["type"] == "output_text":
                        texts.append(content["text"])

        answer = "".join(texts)

        usage = body.get("usage") or {}

        results.append({
            "custom_id": custom_id,
            "question": questions.get(custom_id, ""),
            "answer": answer,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0)
        })


# ─────────────────────────────────────
# STEP 6. 결과 출력
# ─────────────────────────────────────
results.sort(key=lambda x: x["custom_id"])

total_input = 0
total_output = 0

print("\n[고객 문의 분류 결과]")
print("=" * 60)

for result in results:

    print("요청 ID:", result["custom_id"])
    print("고객 문의:", result["question"])
    print("분류 결과:", result["answer"])
    print("-" * 60)

    total_input += result["input_tokens"]
    total_output += result["output_tokens"]

print("\n[전체 처리 결과]")
print("처리 건수:", len(results))
print("입력 토큰:", total_input)
print("출력 토큰:", total_output)
print("전체 토큰:", total_input + total_output)