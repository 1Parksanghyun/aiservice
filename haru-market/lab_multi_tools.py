# -*- coding: utf-8 -*-
"""
[lab07] 상품·재고 조회 도구 + 다중 도구 라우팅 (openai-agents 버전)
모델이 질문마다 알맞은 도구를 고르는지 '숫자로' 확인해야 한다.
- 상품 검색·재고 확인 도구를 추가한다
- 모델이 도구를 고르는 단서는 도구의 이름·설명(독스트링)·인자 설명뿐이다
- 질문마다 '기대하는 도구'를 먼저 적어 두고, 호출 이력과 맞춰 보아 정확도를 센다

사전 준비:
    pip install openai-agents  


실행: python lab_multi_tools.py

LLM이 질문에 적합한 도구를 선택하고, 필요한 경우 여러 도구를 연속적으로 호출하여 답변을 생성하는 구조로, AI Agent 구현의 기초
get_order_status()  : orders.csv로부터 주문 상태 조회	
track_shipping() : orders.csv로부터 배송 정보 및 송장번호 조회	
search_products() : products.csv로부터 상품명, 카테고리, 설명 검색	
check_stock() : 	products.csv로부터 상품 ID로 재고 수량 조회

openai-agents sdk는  도구 등록 : @function_tool ( doc string과 args가 tool과 parameter 에 대한 설명이 됨)
에이전트 객체 생성  : Agent(name, instructions, model, model_settings, tools)  
에이전트 실행 :  Runner.run_sync(agent, question, max_turns=5)
max_turns=5 (도구 호출 최대 4회 + 최종 답변 1회)
result.new_items에  호출 이력이 저장됨
ToolCallItem의  raw_item.name에 호출한 tool function 이름 추출
최종 답변은 result.final_output 속성에서 추출합니다.
"""

import json

import pandas as pd
from agents import Agent, ModelSettings, Runner, function_tool
from agents.items import ToolCallItem

from config import DATA_DIR, MODEL

from lab_order_tools import get_order_status as _get_order_status
from lab_order_tools import track_shipping as _track_shipping

get_order_status = function_tool(_get_order_status)
track_shipping = function_tool(_track_shipping)

PRODUCTS = pd.read_csv(DATA_DIR / "products.csv", dtype=str)


# 새 도구 3: 상품 검색
@function_tool
def search_products(keyword: str) -> list[dict]:
    """상품명·카테고리·설명에서 키워드로 하루마켓 판매 상품을 검색한다.
    상품의 가격, 옵션, 특징, 소재 등 '상품 자체'에 대한 문의에 사용한다.
    주문·배송 상태 조회에는 사용하지 않는다.

    Args:
        keyword: 검색어. 예: '텀블러', '이불커버', '운동화'
    """
    mask = (
        PRODUCTS["product_name"].str.contains(keyword, na=False)
        | PRODUCTS["category"].str.contains(keyword, na=False)
        | PRODUCTS["description"].str.contains(keyword, na=False)
    )

    hits = PRODUCTS[mask].head(5)

    if hits.empty:
        return [{"found": False, "message": f"'{keyword}' 검색 결과가 없습니다."}]

    return [
        {
            "product_id": r["product_id"],
            "product_name": r["product_name"],
            "category": r["category"],
            "price": r["price"],
            "options": r["options"],
            "rating": r["rating"],
            "description": r["description"],
        }
        for _, r in hits.iterrows()
    ]


# 도구 4: 재고 확인
@function_tool
def check_stock(product_id: str) -> dict:
    """상품ID로 현재 재고 수량을 확인한다. 교환 가능 여부·재입고 문의에 사용한다.

    Args:
        product_id: 상품ID. 'P'로 시작한다. 예: P008
    """
    row = PRODUCTS[PRODUCTS["product_id"] == product_id]

    if row.empty:
        return {
            "found": False,
            "message": f"상품 {product_id} 를 찾을 수 없습니다.",
        }

    r = row.iloc[0]
    stock = int(r["stock"])

    return {
        "found": True,
        "product_id": product_id,
        "product_name": r["product_name"],
        "stock": stock,
        "in_stock": stock > 0,
    }


ALL_TOOLS = [
    get_order_status,
    track_shipping,
    search_products,
    check_stock,
]


SYSTEM = """당신은 하루마켓 고객지원 상담원 '하루'입니다.
반드시 도구로 조회한 실제 데이터로만 답합니다. 존댓말, 3~5문장.
조회 결과에 없는 내용(도착 예정일, 옵션별 재고 등)은 추측하지 않고, \
확인되지 않는다고 말합니다."""


def build_agent(tools=ALL_TOOLS) -> Agent:
    """고객지원 에이전트를 만든다."""
    return Agent(
        name="하루",
        instructions=SYSTEM,
        model=MODEL,
        model_settings=ModelSettings(temperature=1.0),
        tools=tools,
    )


def ask(question: str, tools=ALL_TOOLS) -> list[str]:
    """질문을 보내고, 호출된 도구 이름 목록을 반환 (라우팅 검증용)."""

    agent = build_agent(tools)

    # max_turns: 모델 호출 횟수 상한 (도구 호출 최대 4회 + 최종 답변 1회)
    result = Runner.run_sync(agent, question, max_turns=5)

    called = []

    # result.new_items 에 이번 실행 중 생성된 항목(도구 호출, 도구 출력, 메시지)이 순서대로 담긴다
    for item in result.new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None)

            if name is None:  # 호스티드 도구 등 이름이 없는 호출은 건너뜀
                continue

            called.append(name)

            try:
                args = json.loads(getattr(raw, "arguments", "{}") or "{}")
            except json.JSONDecodeError:
                args = {}

            print(f"  [도구] {name}({args})")

    print(f"하루: {str(result.final_output or '').strip()}")

    return called


if __name__ == "__main__":

    shipped = pd.read_csv(DATA_DIR / "orders.csv", dtype=str)

    oid = shipped[shipped["order_status"] == "배송중"].iloc[0]["order_id"]

    # 라우팅 테스트 세트: 질문마다 '기대하는 도구'를 명시
    test_set = [
        (f"주문 {oid} 배송 어디쯤이에요?", "track_shipping"),
        ("텀블러 보온 몇 시간 가나요?", "search_products"),
        ("에어프라이어 재고 있어요?", "search_products"),  # 검색→재고 2단계도 정답
        ("P008 텀블러 민트색 재고 몇 개 남았어요?", "check_stock"),
    ]

    print("■ 라우팅 정확도 테스트")

    correct = 0

    for q, expected in test_set:

        print(f"\n고객: {q}  (기대 도구: {expected})")

        called = ask(q)

        ok = expected in called

        correct += ok

        print(f"  → {'기대한 도구 호출됨' if ok else '라우팅 어긋남: ' + str(called)}")

    print(f"\n라우팅 정확도: {correct}/{len(test_set)}")





