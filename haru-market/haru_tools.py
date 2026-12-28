import json
from datetime import datetime

import pandas as pd
from agents import function_tool

from config import DATA_DIR, ROOT


ORDERS = pd.read_csv(DATA_DIR / "orders.csv", dtype=str)
PRODUCTS = pd.read_csv(DATA_DIR / "products.csv", dtype=str)
CUSTOMERS = pd.read_csv(DATA_DIR / "customers.csv", dtype=str)

TICKETS_PATH = ROOT / "memory_store" / "tickets.json"


#   개인정보 마스킹 유틸
def mask_name(name: str) -> str:
    """김민준 → 김*준"""
    if len(name) <= 1:
        return name

    return name[0] + "*" * (len(name) - 2) + name[-1] if len(name) > 2 else name[0] + "*"


def mask_phone(phone: str) -> str:
    """010-1234-5678 → 010-****-5678"""
    parts = phone.split("-")

    if len(parts) == 3:
        return f"{parts[0]}-****-{parts[2]}"

    return "****"


# 세션 컨텍스트 — "지금 로그인한 고객이 누구인가"
# 실제 서비스라면 웹 세션/JWT 에서 온다. 수업에서는 명시적으로 지정한다.

class CustomerSession:

    def __init__(self, customer_id: str):
        row = CUSTOMERS[CUSTOMERS["customer_id"] == customer_id]

        if row.empty:
            raise ValueError(f"존재하지 않는 고객: {customer_id}")

        self.customer_id = customer_id
        self.name = row.iloc[0]["name"]
        self.grade = row.iloc[0]["grade"]
        self.points = int(row.iloc[0]["points"])

    def __repr__(self):
        return f"CustomerSession({self.customer_id}, {mask_name(self.name)})"


def make_tools(session: CustomerSession):
    """전달받은 세션을 참조하는 도구 함수들을 만들어 dict로 반환한다.

    모델에 제공하는 도구는 customer_id를 인자로 받지 않는다.
    고객별 정보 조회에는 session.customer_id를 사용하고,
    주문 상세 정보를 반환하기 전에 주문자의 ID와 비교한다.

    반환값은 일반 파이썬 함수라서 코드에서 직접 호출할 수 있다.
    에이전트에 연결할 때는 as_agent_tools() 로 FunctionTool 로 바꾼다.
    """

    #  읽기 도구

    def get_my_orders() -> list[dict]:
        """로그인한 고객 본인의 최근 주문 목록을 조회한다.
        고객이 주문번호를 모를 때 먼저 이 도구로 주문을 찾는다.
        """
        rows = ORDERS[ORDERS["customer_id"] == session.customer_id]
        rows = rows.sort_values("ordered_at", ascending=False).head(10)

        if rows.empty:
            return [{"found": False, "message": "주문 내역이 없습니다."}]

        return [
            {
                "order_id": r["order_id"],
                "product_name": r["product_name"],
                "option": r["option"],
                "order_amount": r["order_amount"],
                "ordered_at": r["ordered_at"],
                "status": r["order_status"],
            }
            for _, r in rows.iterrows()
        ]


    def get_order_status(order_id: str) -> dict:
        """주문번호로 본인 주문의 상태·배송 정보를 조회한다.

        Args:
            order_id: 하루마켓 주문번호. 'HR'로 시작한다. 예: HR20260701023
        """

        # 없는 주문번호와 남의 주문번호에 돌려줄 응답은 하나다.
        # 둘이 다르면 그 차이만으로 주문번호가 실제로 있는지 알아낼 수 있다.
        not_found = {
            "found": False,
            "message": f"주문번호 {order_id} 를 찾을 수 없습니다. "
                       "번호를 다시 확인해 주세요.",
        }

        row = ORDERS[ORDERS["order_id"] == order_id]

        if row.empty:
            return not_found

        r = row.iloc[0]

        # 본인 확인 — 다른 고객의 주문이면 없는 주문과 같은 응답을 돌려준다
        if r["customer_id"] != session.customer_id:
            return not_found

        return {
            "found": True,
            "order_id": r["order_id"],
            "product_name": r["product_name"],
            "option": r["option"],
            "quantity": r["quantity"],
            "order_amount": r["order_amount"],
            "ordered_at": r["ordered_at"],
            "status": r["order_status"],
            "courier": r["courier"] if isinstance(r["courier"], str) else "",
            "tracking_no": r["tracking_no"] if isinstance(r["tracking_no"], str) else "",
            "shipped_at": r["shipped_at"] if isinstance(r["shipped_at"], str) else "",
            "delivered_at": r["delivered_at"] if isinstance(r["delivered_at"], str) else "",
        }


    def search_products(keyword: str) -> list[dict]:
        """상품명·카테고리·설명에서 키워드로 판매 상품을 검색한다.
        가격·옵션·특징 등 '상품 자체' 문의에 사용한다. 주문 조회에는 사용하지 않는다.

        Args:
            keyword: 검색어. 예: '텀블러', '이불커버'
        """

        try:
            mask = (
                PRODUCTS["product_name"].str.contains(keyword, na=False)
                | PRODUCTS["category"].str.contains(keyword, na=False)
                | PRODUCTS["description"].str.contains(keyword, na=False)
            )

            hits = PRODUCTS[mask].head(5)

        except Exception as e:      # 검색 중 발생한 예외를 결과로 반환
            return [{"found": False, "error": str(e)}]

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


    def get_my_membership() -> dict:
        """로그인한 고객 본인의 하루클럽 멤버십 등급과 보유 하루포인트를 조회한다.
        등급별 혜택·산정 기준 등 '정책 내용'은 이 도구가 아니라 정책 문서에서 확인한다.
        """

        return {
            "customer_id": session.customer_id,
            "name": mask_name(session.name),
            "grade": session.grade,
            "points": session.points,
        }


    def check_stock(product_id: str) -> dict:
        """상품ID로 재고 수량을 확인한다. 교환 가능 여부·재입고 문의에 사용한다.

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


    #   쓰기 도구 (부작용 있음 — 파일에 기록된다)
    def create_ticket(category: str, summary: str, urgency: str = "보통") -> dict:
        """[쓰기] 상담원 처리가 필요한 문의를 티켓으로 등록한다.
        AI가 해결하지 못한 문의, 상담원 연결 요청, 계정·결제 문제에 사용한다.

        Args:
            category: 티켓 분류. 제품문의/주문배송조회/환불교환/계정결제/
                      상담원연결/기타 중 하나
            summary: 상담원이 볼 한 줄 요약 (고객 상황 + 요청 사항)
            urgency: 낮음/보통/높음
        """

        TICKETS_PATH.parent.mkdir(exist_ok=True)

        tickets = []

        if TICKETS_PATH.exists():
            tickets = json.loads(
                TICKETS_PATH.read_text(encoding="utf-8")
            )

        ticket = {
            "ticket_id": f"T{len(tickets) + 1:05d}",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "customer_id": session.customer_id,
            "customer_name": mask_name(session.name),  # 마스킹된 이름만 기록
            "category": category,
            "summary": summary,
            "urgency": urgency,
            "status": "접수",
        }

        tickets.append(ticket)

        TICKETS_PATH.write_text(
            json.dumps(tickets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "created": True,
            "ticket_id": ticket["ticket_id"],
            "message": f"티켓 {ticket['ticket_id']} 접수 완료. "
                       "상담원이 순차적으로 연락드립니다.",
        }


    return {
        "get_my_orders": get_my_orders,
        "get_order_status": get_order_status,
        "get_my_membership": get_my_membership,
        "search_products": search_products,
        "check_stock": check_stock,
        "create_ticket": create_ticket,
    }


def as_agent_tools(funcs: dict) -> list:
    """일반 함수 dict 를 openai-agents 의 FunctionTool 리스트로 바꾼다.

    함수 이름이 도구 이름, 독스트링의 설명과 Args 항목이 도구·인자 설명이 된다.
    """
    return [function_tool(fn) for fn in funcs.values()]

