#Batch 작업 상태 확인
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

# 저장된 Batch ID 읽기
with open("batch_id.txt", "r", encoding="utf-8") as f:
    batch_id = f.read().strip()

print("Batch ID:", batch_id)

terminal_statuses = [
    "completed",
    "failed",
    "expired",
    "cancelled"
]

start_time = time.perf_counter()

# 30초 간격으로 Batch 작업 상태 확인
while True:

    batch = client.batches.retrieve(batch_id)

    print("\n[Batch 작업 상태]")
    print("Status:", batch.status)

    counts = batch.request_counts

    if counts:
        print("전체 요청:", counts.total)
        print("완료 요청:", counts.completed)
        print("실패 요청:", counts.failed)

    if batch.status in terminal_statuses:

        print("\n[Batch 작업 종료]")
        print("최종 상태:", batch.status)
        print("Output File ID:", batch.output_file_id)
        print("Error File ID:", batch.error_file_id)

        if batch.errors:
            print("오류 정보:", batch.errors)

        break

    print("30초 후 다시 확인합니다.")
    time.sleep(30)

elapsed = time.perf_counter() - start_time

print(f"\n상태 확인 경과 시간: {elapsed:.2f}초")