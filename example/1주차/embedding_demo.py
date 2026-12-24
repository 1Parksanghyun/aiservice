"""
OpenAI Embeddings 실습 코드
────────────────────────────────────────────────────────
텍스트를 숫자 벡터(embedding)로 변환하고,
그 벡터들 사이의 "의미적 유사도(cosine similarity)"를
직접 비교해보는 최소 예제입니다.

실행 전 준비:
    pip install openai numpy
    export OPENAI_API_KEY="sk-..."   (또는 .env 파일 + python-dotenv 사용)
"""

import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

# 사용할 임베딩 모델
# - text-embedding-3-small : 저렴하고 빠름 (1536차원, 기본값)
# - text-embedding-3-large : 더 정확하지만 비용/차원이 큼 (3072차원)
EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding(text: str) -> np.ndarray:
    """텍스트 한 개를 숫자 벡터(임베딩)로 변환"""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    vector = response.data[0].embedding
    return np.array(vector)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """두 벡터 사이의 코사인 유사도 (-1 ~ 1, 1에 가까울수록 의미가 비슷함)"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    # ── 1) 텍스트 하나를 벡터로 변환해보기 ─────────────────
    sample_text = "오늘 날씨가 정말 좋네요."
    vec = get_embedding(sample_text)

    print(f"입력 문장: {sample_text!r}")
    print(f"벡터 차원 수: {vec.shape[0]}")
    print(f"벡터 앞부분 5개 값: {vec[:5]}\n")

    # ── 2) 여러 문장을 벡터로 변환해서 유사도 비교하기 ────
    sentences = [
        "오늘 날씨가 정말 좋네요.",       # 기준 문장(0)과 의미가 비슷함
        "하늘이 맑고 화창한 하루입니다.",  # 기준 문장(0)과 의미가 비슷함
        "저는 강아지를 키우고 있어요.",    # 기준 문장(0)과 관련 없음
        "The weather is really nice today.",  # 0번과 같은 의미, 다른 언어
    ]

    print("문장 목록:")
    for i, s in enumerate(sentences):
        print(f"  [{i}] {s}")
    print()

    # 문장들을 한 번에 임베딩 (여러 개를 리스트로 넘기면 한 번의 API 호출로 처리됨)
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=sentences)
    vectors = [np.array(d.embedding) for d in response.data]

    # 0번 문장을 기준으로 나머지 문장들과의 유사도 계산
    base_idx = 0
    print(f"[{base_idx}] '{sentences[base_idx]}' 기준 유사도 비교:")
    for i, v in enumerate(vectors):
        if i == base_idx:
            continue
        sim = cosine_similarity(vectors[base_idx], v)
        print(f"  vs [{i}] {sentences[i]!r:45s} → 유사도: {sim:.4f}")


if __name__ == "__main__":
    main()