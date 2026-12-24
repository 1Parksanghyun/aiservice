import os
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

SAMPLE_DOC_PATH = Path(__file__).parent / "sample_knowledge.txt"


def prepare_sample_doc() -> None:
    """실습용 샘플 문서가 없으면 하나 만들어둠"""
    if not SAMPLE_DOC_PATH.exists():
        SAMPLE_DOC_PATH.write_text(
            "회사 휴가 정책 안내\n\n"
            "1. 연차는 입사일 기준 매년 15일이 부여됩니다.\n"
            "2. 병가는 연차와 별도로 연 10일까지 사용할 수 있으며, 진단서 제출이 필요합니다.\n"
            "3. 육아휴직은 최대 1년까지 신청 가능하며, 인사팀에 최소 30일 전 신청해야 합니다.\n"
            "4. 사용하지 않은 연차는 다음 해로 최대 5일까지 이월됩니다.\n"
            "5. 반차는 오전/오후 단위로 신청 가능하며, 0.5일로 계산됩니다.\n",
            encoding="utf-8",
        )
        print(f"  → 실습용 샘플 문서 생성: {SAMPLE_DOC_PATH.name}")


def create_vector_store(name: str = "실습용 문서 저장소"):
    """Vector Store(벡터 저장소) 생성"""
    vector_store = client.vector_stores.create(name=name)
    print(f"  → Vector Store 생성 완료: id={vector_store.id}, name={vector_store.name}")
    return vector_store


def upload_and_index_file(vector_store_id: str, file_path: Path):
    """
    파일을 업로드하고 벡터 저장소에 색인(청크화 + 임베딩)한다.
    upload_and_poll은 업로드 -> 색인 완료까지 자동으로 대기해준다.
    """
    with open(file_path, "rb") as f:
        vector_store_file = client.vector_stores.files.upload_and_poll(
            vector_store_id=vector_store_id,
            file=f,
        )
    print(f"  → 파일 색인 완료: file_id={vector_store_file.id}, status={vector_store_file.status}")
    return vector_store_file


def search_vector_store(vector_store_id: str, query: str):
    """
    벡터 저장소에서 쿼리와 관련된 청크(chunk)를 직접 검색.
    실제로 문서가 어떻게 청크화되어 저장되어 있는지 확인할 수 있다.
    """
    results = client.vector_stores.search(
        vector_store_id=vector_store_id,
        query=query,
    )
    print(f"  → 검색 결과 {len(results.data)}건:")
    for i, item in enumerate(results.data, start=1):
        print(f"\n  [{i}] score={item.score:.4f} (file: {item.filename})")
        for content in item.content:
            # 청크로 잘린 텍스트 일부 출력
            snippet = content.text[:150].replace("\n", " ")
            print(f"      내용: {snippet}...")
    return results


def ask_with_file_search(vector_store_id: str, question: str) -> str:
    """
    Responses API의 file_search 도구를 이용해,
    벡터 저장소 내용을 참고한 자연어 답변을 생성한다.
    """
    response = client.responses.create(
        model="gpt-5.6-luna",
        input=question,
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": [vector_store_id],
            }
        ],
    )
    return response.output_text


def main():
    prepare_sample_doc()

    # 1) Vector Store 생성
    print("[1] Vector Store 생성")
    vector_store = create_vector_store()

    # 2) 문서 업로드 + 자동 청크화/색인
    print("\n[2] 문서 업로드 및 색인 (자동 청크화)")
    upload_and_index_file(vector_store.id, SAMPLE_DOC_PATH)

    # 3) 청크 단위 원문 검색 (실제 청크가 어떻게 저장됐는지 확인)
    print("\n[3] 청크(chunk) 검색")
    search_vector_store(vector_store.id, "연차는 며칠 부여되나요?")

    # 4) file_search 도구로 자연어 질의응답
    print("\n[4] file_search 기반 자연어 질의응답")
    answer = ask_with_file_search(vector_store.id, "육아휴직은 언제까지 신청해야 하나요?")
    print(f"  → 답변: {answer}")


if __name__ == "__main__":
    main()