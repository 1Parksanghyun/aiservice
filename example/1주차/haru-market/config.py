# -*- coding: utf-8 -*-
"""모든 실습 공통 설정   .env 로드, Gemini 클라이언트, 데이터 경로.

모든 lesson 파일은 이 모듈을 통해 클라이언트를 얻는다:

    from config import get_client, MODEL
    client = get_client()
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 프로젝트 루트 (이 파일이 있는 폴더)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# .env 를 읽어 환경변수로 등록 (.env 는 커밋 금지)
load_dotenv(ROOT / ".env")

#MODEL = os.getenv("GPT_MODEL", "gpt-6-luna")
MODEL = os.getenv("GPT_MODEL", "gpt-5.6-luna")
EMBEDDING_MODEL = os.getenv("GPT_EMBEDDING_MODEL", "text-embedding-3-small")

def get_client():
    """openai api 클라이언트를 생성한다. OPENAI_API_KEY 가 없으면 안내 후 종료."""    

    api_key = os.getenv("OPENAI_API_KEY")     
    if not api_key or api_key.startswith("여기에"):
        raise SystemExit(
            "[설정 필요] OPENAI_API_KEY 가 없습니다.\n"
            "  1) https://platform.openai.com/api-keys 에서 키 발급\n"
            "  2) 프로젝트 루트에서: cp .env.example .env\n"
            "  3) .env 파일에 키 입력 후 다시 실행"
        )
    return OpenAI(api_key=api_key)


def print_usage(response, label: str = ""):
    """응답의 토큰 사용량을 출력 — lab02부터 '비용 감각'을 잡는 습관."""
    u = response.usage_metadata
    print(f"  [토큰{(' ' + label) if label else ''}] "
          f"입력 {u.prompt_token_count} + 출력 {u.candidates_token_count} "
          f"= 총 {u.total_token_count}")


if __name__ == "__main__":
    # 환경 점검:  python config.py
    key = os.getenv("OPENAI_API_KEY") or ""
    ok = bool(key) and not key.startswith("여기에")
    print("프로젝트 폴더 :", ROOT)
    print("데이터 폴더   :", DATA_DIR,
          "(있음)" if DATA_DIR.exists() else "(없음 — 폴더 위치를 확인하세요)")
    print("기본 모델     :", MODEL)
    print("임베딩 모델   :", EMBEDDING_MODEL)
    print("API 키        :",
          "찾음" if ok else "없음 — .env 파일에 OPENAI_API_KEY 를 넣으세요")
