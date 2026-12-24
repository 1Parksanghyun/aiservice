"""
OpenAI Files API 실습 코드
────────────────────────────────────────────────────────
Assistants, Batch, Vision 등 다른 API에서 참조할 수 있도록
파일을 업로드하고 관리(조회/다운로드/삭제)하는 최소 예제입니다.

주요 purpose 값:
  - "assistants" : Assistants API에서 참조할 문서
  - "vision"      : 이미지 입력 (Vision)
  - "batch"       : Batch API 입력용 jsonl
  - "fine-tune"   : 파인튜닝용 학습 데이터
  - "user_data"   : 그 외 범용 사용자 데이터


upload_file(path, purpose) : client.files.create(file=열린파일, purpose="user_data")로 파일을 서버에 업로드. 응답으로 id(예: file-abc123), filename, bytes, purpose가 돌아옵니다.
list_files(purpose) : client.files.list()로 내 계정에 업로드된 파일 전체 목록 조회. purpose를 넘기면 특정 용도의 파일만 필터링 가능.
retrieve_file_info(file_id) : client.files.retrieve(file_id)로 특정 파일 하나의 메타데이터(이름, 크기, 생성시각, 용도)만 조회.
download_file_content(file_id, save_as) : client.files.content(file_id)로 업로드했던 파일의 실제 내용을 다시 받아서 로컬에 저장. (메타데이터가 아니라 진짜 바이트 데이터)
delete_file(file_id) : client.files.delete(file_id)로 파일 삭제. 삭제 후엔 같은 file_id로 더 이상 조회/다운로드 불가능.
"""

import os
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

SAMPLE_FILE_PATH = Path(__file__).parent / "sample_upload.txt"


def prepare_sample_file() -> None:
    """실습용 샘플 텍스트 파일이 없으면 하나 만들어둠"""
    if not SAMPLE_FILE_PATH.exists():
        SAMPLE_FILE_PATH.write_text(
            "OpenAI Files API 실습용 샘플 문서입니다.\n"
            "이 파일은 업로드 → 조회 → 다운로드 → 삭제 흐름을 보여주기 위해 만들어졌습니다.\n",
            encoding="utf-8",
        )
        print(f"  → 실습용 샘플 파일 생성: {SAMPLE_FILE_PATH.name}")


def upload_file(path: Path, purpose: str = "user_data"):
    """파일을 OpenAI 서버에 업로드"""
    with open(path, "rb") as f:
        uploaded = client.files.create(file=f, purpose=purpose)
    print(f"  → 업로드 완료: id={uploaded.id}, filename={uploaded.filename}, "
          f"bytes={uploaded.bytes}, purpose={uploaded.purpose}")
    return uploaded


def list_files(purpose: str | None = None):
    """업로드된 파일 목록 조회 (purpose로 필터링 가능)"""
    files = client.files.list(purpose=purpose) if purpose else client.files.list()
    print(f"  → 총 {len(files.data)}개 파일:")
    for f in files.data:
        print(f"     - {f.id} | {f.filename} | {f.bytes} bytes | purpose={f.purpose}")
    return files


def retrieve_file_info(file_id: str):
    """특정 파일의 메타데이터 조회"""
    info = client.files.retrieve(file_id)
    print(f"  → 조회 결과: filename={info.filename}, bytes={info.bytes}, "
          f"created_at={info.created_at}, purpose={info.purpose}")
    return info


def download_file_content(file_id: str, save_as: str):
    """업로드된 파일의 실제 내용을 다시 받아 로컬에 저장"""
    content = client.files.content(file_id)
    out_path = Path(__file__).parent / save_as
    out_path.write_bytes(content.read())
    print(f"  → 다운로드 완료: {out_path.name}")
    return out_path


def delete_file(file_id: str):
    """파일 삭제"""
    result = client.files.delete(file_id)
    print(f"  → 삭제 결과: id={result.id}, deleted={result.deleted}")
    return result


def main():
    prepare_sample_file()

    # ── 1) 업로드 ────────────────────────────────────────
    print("[1] 파일 업로드")
    uploaded = upload_file(SAMPLE_FILE_PATH, purpose="assistants")
    file_id = uploaded.id

    # ── 2) 전체 파일 목록 조회 ───────────────────────────
    print("\n[2] 업로드된 파일 목록 조회")
    list_files()

    # ── 3) 방금 올린 파일의 메타데이터 조회 ──────────────
    print(f"\n[3] 파일 정보 조회 (id={file_id})")
    retrieve_file_info(file_id)

    # ── 4) 파일 내용 다운로드 ────────────────────────────
    print(f"\n[4] 파일 내용 다운로드")
    download_file_content(file_id, save_as="downloaded_copy.txt")

    # ── 5) 파일 삭제 ─────────────────────────────────────
    print(f"\n[5] 파일 삭제")
    delete_file(file_id)

    print("\n완료! 삭제 후에는 같은 file_id로 조회/다운로드가 불가능합니다.")


if __name__ == "__main__":
    main()