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
    멀티턴 대화를 관리하는 클래스.
    messages 리스트에 대화 기록을 누적하여 이전 맥락을 유지합니다.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns  # None이면 무제한
        self.messages = [{"role": "system", "content": system_prompt}]

    def ask(self, user_input: str, temperature: float = 0.7, max_tokens: int = 1000) -> str:
        """사용자 입력을 받아 대화 기록에 추가하고, 모델 응답을 반환합니다."""
        self.messages.append({"role": "user", "content": user_input})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            answer = response.choices[0].message.content

            # assistant 응답도 히스토리에 추가해야 다음 턴에서 맥락이 유지됩니다.
            self.messages.append({"role": "assistant", "content": answer})

            self._trim_history()
            return answer

        except Exception as e:
            # 실패 시 방금 추가한 user 메시지를 롤백 (히스토리 오염 방지)
            self.messages.pop()
            return f"오류가 발생했습니다: {e}"

    def _trim_history(self):
        """
        토큰 비용/컨텍스트 길이 관리를 위해 오래된 대화를 잘라냅니다.
        system 메시지는 항상 유지하고, 최근 N턴(user+assistant 쌍)만 보존합니다.
        """
        if self.max_history_turns is None:
            return

        system_msg = self.messages[0]
        conversation = self.messages[1:]  # system 제외

        max_messages = self.max_history_turns * 2  # user+assistant = 1턴당 2개 메시지
        if len(conversation) > max_messages:
            conversation = conversation[-max_messages:]

        self.messages = [system_msg] + conversation

    def reset(self):
        """대화 기록을 초기화합니다."""
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def show_history(self):
        """현재까지의 대화 기록을 출력합니다 (디버깅용)."""
        for msg in self.messages:
            role = msg["role"]
            content = msg["content"]
            print(f"[{role}] {content}")


if __name__ == "__main__":
    chat = MultiTurnChat(max_history_turns=10)

    print("=== 멀티턴 대화 챗봇 ===")
    print("명령어: 'exit' 종료 / 'reset' 대화 초기화 / 'history' 대화 기록 보기\n")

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