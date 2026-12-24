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


class MultiTurnChat:
    """
    Responses API 기반 멀티턴 대화 관리 클래스.
    messages 리스트에 대화 기록을 누적하여 이전 맥락을 유지합니다.
    """

    def __init__(
        self,
        model: str = "gpt-5.6-luna",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns

        # 대화 기록 초기화
        self.messages = []

        if max_history_turns is not None and max_history_turns < 0:
            raise ValueError("max_history_turns는 0 이상이어야 합니다.")

    def ask(
        self,
        user_input: str,        
        max_tokens: int = 1000
    ) -> str:
        """
        사용자 입력과 이전 대화 기록을 Responses API에 전달하고
        모델 응답을 반환합니다.
        """

        # 사용자 메시지 생성
        user_message = {
            "role": "user",
            "content": user_input
        }

        # 기존 대화 기록과 현재 질문 결합
        input_messages = self.messages + [user_message]

        try:
            response = client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=input_messages,               
                max_output_tokens=max_tokens,
                store=False
            )

            # 응답 상태 확인
            if response.status != "completed":
                return f"응답이 완료되지 않았습니다: {response.status}"

            # 응답 텍스트 추출
            answer = response.output_text

            if not answer:
                return "텍스트 응답이 생성되지 않았습니다."

            # API 호출 성공 후 대화 기록에 추가
            self.messages.append(user_message)

            self.messages.append({
                "role": "assistant",
                "content": answer
            })

            # 오래된 대화 기록 제거
            self._trim_history()

            return answer

        except Exception as e:
            return f"오류가 발생했습니다: {e}"

    def _trim_history(self):
        """
        토큰 비용 및 컨텍스트 길이 관리를 위해
        최근 N턴(user + assistant)만 보존합니다.
        """

        if self.max_history_turns is None:
            return

        if self.max_history_turns == 0:
            self.messages = []
            return

        max_messages = self.max_history_turns * 2

        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def reset(self):
        """대화 기록을 초기화합니다."""

        self.messages = []

    def show_history(self):
        """현재까지의 대화 기록을 출력합니다."""

        print("\n=== 대화 기록 ===")

        print(f"[system] {self.system_prompt}")

        for msg in self.messages:
            role = msg["role"]
            content = msg["content"]

            print(f"[{role}] {content}")

        print(f"\n전체 대화 턴 수: {len(self.messages) // 2}")
        print("=================\n")


if __name__ == "__main__":

    chat = MultiTurnChat(max_history_turns=10)

    print("=== Responses API 멀티턴 대화 챗봇 ===")
    print("명령어:")
    print("  exit    : 종료")
    print("  reset   : 대화 초기화")
    print("  history : 대화 기록 보기\n")

    while True:

        user_input = input("사용자: ").strip()

        if user_input.lower() in ("exit", "quit", "종료"):
            print("대화를 종료합니다.")
            break

        elif user_input.lower() == "reset":
            chat.reset()
            print("대화 기록이 초기화되었습니다.")
            continue

        elif user_input.lower() == "history":
            chat.show_history()
            continue

        elif not user_input:
            continue

        answer = chat.ask(user_input)

        print(f"어시스턴트: {answer}\n")