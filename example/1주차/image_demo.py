 

import base64
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

# 사용할 이미지 모델
IMAGE_MODEL = "gpt-image-1"

GENERATED_PATH = "generated.png"
EDITED_PATH = "edited.png"


def save_b64_image(b64_data: str, path: str) -> None:
    """API가 돌려준 base64 이미지 데이터를 파일로 저장"""
    image_bytes = base64.b64decode(b64_data)
    with open(path, "wb") as f:
        f.write(image_bytes)
    print(f"  → 저장됨: {path}")


def generate_image(prompt: str, path: str) -> None:
    """텍스트 프롬프트만으로 새 이미지를 생성"""
    print(f"[생성] prompt: {prompt!r}")
    result = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt,
        size="1024x1024",   # 지원 크기: 1024x1024, 1024x1536, 1536x1024, auto
        n=1,                 # 한 번에 생성할 이미지 개수
    )
    save_b64_image(result.data[0].b64_json, path)


def edit_image(source_path: str, prompt: str, path: str) -> None:
    """기존 이미지를 프롬프트에 따라 수정"""
    print(f"[편집] prompt: {prompt!r}")
    with open(source_path, "rb") as img_file:
        result = client.images.edit(
            model=IMAGE_MODEL,
            image=[img_file],   # 여러 장을 리스트로 넘길 수도 있음
            prompt=prompt,
            size="1024x1024",
        )
    save_b64_image(result.data[0].b64_json, path)


def main():
    # ── 1) 텍스트 → 이미지 생성 ─────────────────────────
    generate_image(
        prompt="파란 하늘 아래 초원 위에 앉아있는 하얀 고양이, 동화책 삽화 스타일",
        path=GENERATED_PATH,
    )

    # ── 2) 방금 만든 이미지를 프롬프트로 편집 ────────────
    #    (마스크 없이 요청하면 모델이 스스로 판단해서 이미지 전체를 자연스럽게 수정함)
    edit_image(
        source_path=GENERATED_PATH,
        prompt="같은 고양이에게 빨간 목도리를 씌워줘. 배경은 그대로 유지.",
        path=EDITED_PATH,
    )

    print("\n완료! 아래 두 파일을 비교해보세요:")
    print(f"  - 원본 생성 이미지: {GENERATED_PATH}")
    print(f"  - 편집된 이미지    : {EDITED_PATH}")


if __name__ == "__main__":
    main()