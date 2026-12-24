import os
import json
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

# 대화 기록을 저장할 로컬 파일 경로
CHAT_HISTORY_PATH = Path(__file__).parent / "chat_history.json"


class MultiTurnChat:
    """
    멀티턴 대화를 관리하는 클래스 (Responses API 사용).
    대화 기록(user/assistant 메시지)은 메모리 리스트가 아니라
    로컬 JSON 파일(chat_history.json)에 저장되어 프로그램을 재시작해도 유지됩니다.
    system 메시지는 대화 기록이 아니라 instructions 파라미터로 매 호출 시 별도 전달됩니다.
    """

    def __init__(
        self,
        model: str = "gpt-5.6-luna",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
        history_path: Path = CHAT_HISTORY_PATH,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns  # None이면 무제한
        self.history_path = history_path

        # 파일에서 기존 대화 기록을 불러와서 시작 (없으면 빈 리스트)
        self.history = self._load_history()

    # ── 파일 입출력 유틸 ─────────────────────────
    def _load_history(self) -> list[dict]:
        """로컬 JSON 파일에서 대화 기록을 불러온다."""
        if self.history_path.exists():
            try:
                with open(self.history_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save_history(self) -> None:
        """현재 대화 기록을 로컬 JSON 파일에 저장한다."""
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    # ── 대화 로직 ───────────────────────────────
    def ask(self, user_input: str, temperature: float = 0.7, max_output_tokens: int = 1000) -> str:
        """사용자 입력을 받아 대화 기록에 추가하고, 모델 응답을 반환합니다."""
        self.history.append({"role": "user", "content": user_input})

        try:
            response = client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=self.history,
                #temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            answer = response.output_text

            # assistant 응답도 히스토리에 추가해야 다음 턴에서 맥락이 유지됩니다.
            self.history.append({"role": "assistant", "content": answer})

            self._trim_history()
            self._save_history()  # 매 턴마다 파일에 즉시 저장 (영속화)
            return answer

        except Exception as e:
            # 실패 시 방금 추가한 user 메시지를 롤백 (히스토리 오염 방지)
            self.history.pop()
            return f"오류가 발생했습니다: {e}"

    def _trim_history(self):
        """
        토큰 비용/컨텍스트 길이 관리를 위해 오래된 대화를 잘라냅니다.
        최근 N턴(user+assistant 쌍)만 보존합니다.
        """
        if self.max_history_turns is None:
            return

        max_messages = self.max_history_turns * 2  # user+assistant = 1턴당 2개 메시지
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def reset(self):
        """대화 기록을 초기화하고, 로컬 파일도 함께 비웁니다."""
        self.history = []
        self._save_history()

    def show_history(self):
        """현재까지의 대화 기록을 출력합니다 (디버깅용)."""
        print(f"[파일 위치] {self.history_path.resolve()}")
        print(f"[system(instructions)] {self.system_prompt}")
        for msg in self.history:
            role = msg["role"]
            content = msg["content"]
            print(f"[{role}] {content}")


if __name__ == "__main__":
    chat = MultiTurnChat(max_history_turns=10)

    print("=== 멀티턴 대화 챗봇 (Responses API + 로컬 파일 저장) ===")
    print(f"대화 기록 파일: {CHAT_HISTORY_PATH.name}")
    print("명령어: 'exit' 종료 / 'reset' 대화 초기화 / 'history' 대화 기록 보기\n")

    while True:
        user_input = input("사용자: ").strip()

        if user_input.lower() in ("exit", "quit", "종료"):
            print("대화를 종료합니다.")
            break
        elif user_input.lower() == "reset":
            chat.reset()
            print("대화 기록이 초기화되었습니다. (파일도 함께 비워짐)")
            continue
        elif user_input.lower() == "history":
            chat.show_history()
            continue
        elif not user_input:
            continue

        answer = chat.ask(user_input)
        print(f"어시스턴트: {answer}\n")