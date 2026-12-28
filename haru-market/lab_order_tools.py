"""
tools는 type hint와 doc string에서 자동 생성하거나 name, description, parameters를 직접 작성합니다
MAX_TOOL_ROUNDS = 4로 한도에 도달하면 tool_choice="none"으로 도구 호출을 막아 텍스트 답변으로 끝나게 합니다.

"""
import os
from config import MODEL, get_client, DATA_DIR
import json
import pandas as pd
 
client = get_client()

ORDERS = pd.read_csv(DATA_DIR / "orders.csv", dtype=str)

#도구 1: 주문 상태 조회
def get_order_status(order_id: str) -> dict:
    """하루마켓 주문번호로 주문 상태를 조회한다."""
    row = ORDERS[ORDERS["order_id"] == order_id]

    if row.empty:
        return {
            "found": False,
            "message": f"주문번호 {order_id} 를 찾을 수 없습니다.",
        }

    r = row.iloc[0]

    return {
        "found": True,
        "order_id": r["order_id"],
        "product_name": r["product_name"],
        "option": r["option"],
        "quantity": r["quantity"],
        "order_amount": r["order_amount"],
        "ordered_at": r["ordered_at"],
        "status": r["order_status"],
    }


#도구 2: 배송 추적
def track_shipping(order_id: str) -> dict:
    """주문번호로 택배사·송장번호·출고일·배송완료일을 조회한다."""
    row = ORDERS[ORDERS["order_id"] == order_id]

    if row.empty:
        return {
            "found": False,
            "message": f"주문번호 {order_id} 를 찾을 수 없습니다.",
        }

    r = row.iloc[0]

    if not isinstance(r["tracking_no"], str) or r["tracking_no"] == "":
        return {
            "found": True, "shipped": False,
            "status": r["order_status"],
            "message": "아직 출고 전이라 송장이 등록되지 않았습니다. "
                       "출고된 뒤 다시 조회하면 확인할 수 있습니다.",
        }

    return {
        "found": True, "shipped": True,
        "courier": r["courier"], "tracking_no": r["tracking_no"],
        "shipped_at": r["shipped_at"],
        "delivered_at": r["delivered_at"] if isinstance(r["delivered_at"], str) else "배송중",
        "status": r["order_status"],
    }


TOOLS = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "하루마켓 주문번호로 주문 상태(상품명·옵션·수량·결제금액·주문일시)를 조회한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "하루마켓 주문번호. 'HR'로 시작한다. 예: HR20260701023",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "track_shipping",
        "description": "주문번호로 택배사·송장번호·출고일·배송완료일을 조회한다. 배송 위치 문의에 사용한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "하루마켓 주문번호. 'HR'로 시작한다.",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


# 모델이 요청한 함수 이름 → 실제 파이썬 함수
TOOL_FUNCS = {
    "get_order_status": get_order_status,
    "track_shipping": track_shipping,
}

SYSTEM = """당신은 하루마켓 고객지원 상담원 '하루'입니다.
주문 관련 문의는 반드시 도구로 조회한 실제 데이터로만 답합니다.
조회 결과에 없는 내용(도착 예정 시간 등)은 추측하지 않습니다.
존댓말로 3~5문장 이내로 답하고, 마지막에 다음 행동을 안내합니다."""


def run_tool(name: str, args: dict) -> str:
    """도구를 실행하고 결과를 JSON 문자열로 돌려준다 (NaN은 null로 정리)."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        result = {"error": f"알 수 없는 도구: {name}"}
    else:
        try:
            result = func(**args)
        except Exception as e:  # 도구 오류도 모델에게 알려 스스로 대응하게 한다
            result = {"error": str(e)}

    result = {k: (None if pd.isna(v) else v) if not isinstance(v, (dict, list)) else v
              for k, v in result.items()}
    return json.dumps(result, ensure_ascii=False)

MAX_TOOL_ROUNDS = 4


def ask(question: str):
    print(f"\n고객: {question}")

    input_items = [{"role": "user", "content": question}]

    # 자동 함수 호출 대신 왕복을 직접 처리한다
    for turn in range(MAX_TOOL_ROUNDS + 1):
        response = client.responses.create(
            model=MODEL,
            instructions=SYSTEM,
            input=input_items,
            temperature=1.0,
            tools=TOOLS,
            # 마지막 차례에는 도구 호출을 막아 반드시 텍스트 답변으로 끝나게 한다
            tool_choice="auto" if turn < MAX_TOOL_ROUNDS else "none",
        )

        # 모델의 출력(도구 요청 포함)을 대화 기록에 그대로 이어 붙인다
        input_items += response.output

        function_calls = [it for it in response.output if it.type == "function_call"]
        if not function_calls:
            break  # 도구 요청이 없으면 최종 답변이다

        for fc in function_calls:
            args = json.loads(fc.arguments)

            # 어떤 도구가 실제로 불렸는지 이력 확인 (디버깅 습관)
            print(f"  [도구 호출] {fc.name}({args})")

            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": run_tool(fc.name, args),
                }
            )

    print(f"하루: {response.output_text}")


if __name__ == "__main__":

    # 실제 존재하는 주문번호를 데이터에서 하나 뽑아 시연
    shipped = ORDERS[ORDERS["order_status"] == "배송중"].iloc[0]["order_id"]
    preparing = ORDERS[ORDERS["order_status"] == "배송준비"].iloc[0]["order_id"]

    ask(f"주문번호 {shipped} 로 주문한 상품이 뭐였죠? 결제 금액도 알려주세요.")

    ask(f"{preparing} 주문했는데 송장번호 알려주세요.")

    ask("주문번호 HR99999999999 배송 조회해 주세요.")  # 존재하지 않는 주문

