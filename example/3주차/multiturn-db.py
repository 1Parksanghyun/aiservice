#python -c "import sqlite3; print(sqlite3.sqlite_version)"
"""
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,   -- 메시지 고유 ID (자동 증가)
    session_id TEXT NOT NULL,               -- 어느 대화 세션인지 구분
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),  -- 발화자
    content TEXT NOT NULL,                  -- 메시지 내용
    created_at TEXT NOT NULL                -- 저장 시각 (ISO 8601 문자열)
);

"""

import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

# 대화 기록을 저장할 SQLite DB 파일 경로
DB_PATH = Path(__file__).parent / "chat_history.db"


class MultiTurnChat:
    """
    멀티턴 대화를 관리하는 클래스 (Responses API 사용).
    대화 기록(user/assistant 메시지)은 메모리 리스트 대신 SQLite DB에 저장됩니다.
    session_id로 대화를 구분하므로, 여러 대화 세션을 독립적으로 관리할 수 있습니다.
    system 메시지는 대화 기록이 아니라 instructions 파라미터로 매 호출 시 별도 전달됩니다.
    """

    def __init__(
        self,
        model: str = "gpt-5.6-luna",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
        db_path: Path = DB_PATH,
        session_id: str = "default",
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns  # None이면 무제한
        self.db_path = db_path
        self.session_id = session_id

        self._init_db()

    # ── DB 초기화 ────────────────────────────────
    def _get_connection(self) -> sqlite3.Connection:
        """매 호출마다 새 커넥션을 열고 사용 후 닫는 방식(간단한 스크립트에 적합)"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # 결과를 dict처럼 컬럼명으로 접근 가능하게
        return conn

    def _init_db(self) -> None:
        """messages 테이블이 없으면 생성"""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            # session_id로 조회가 잦으므로 인덱스 생성
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages (session_id)
            """)
            conn.commit()

    # ── DB 입출력 ────────────────────────────────
    @property
    def history(self) -> list[dict]:
        """
        현재 세션의 전체 대화 기록을 DB에서 조회해 반환.
        Responses API의 input 형식({"role":..., "content":...})으로 반환.
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (self.session_id,),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def _insert_message(self, role: str, content: str) -> None:
        """메시지 한 건을 DB에 저장"""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (self.session_id, role, content, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

    # ── 대화 로직 ───────────────────────────────
    def ask(self, user_input: str, temperature: float = 0.7, max_output_tokens: int = 1000) -> str:
        """사용자 입력을 DB에 저장하고, 모델 응답을 받아 DB에 저장 후 반환합니다."""
        self._insert_message("user", user_input)

        try:
            # DB에서 최신 대화 기록을 불러와 API에 전달 (트리밍 적용된 버전)
            current_history = self._get_trimmed_history()

            response = client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=current_history,
                #temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            answer = response.output_text

            self._insert_message("assistant", answer)
            return answer

        except Exception as e:
            # 실패 시 방금 저장한 user 메시지를 DB에서 롤백 (히스토리 오염 방지)
            self._delete_last_message("user", user_input)
            return f"오류가 발생했습니다: {e}"

    def _get_trimmed_history(self) -> list[dict]:
        """
        토큰 비용/컨텍스트 길이 관리를 위해, 최근 N턴(user+assistant 쌍)만 API에 전달.
        DB 자체에서는 전체 기록을 계속 보존합니다 (원할 경우 로그로 활용 가능).
        """
        full_history = self.history
        if self.max_history_turns is None:
            return full_history

        max_messages = self.max_history_turns * 2
        return full_history[-max_messages:]

    def _delete_last_message(self, role: str, content: str) -> None:
        """가장 최근에 저장된 특정 메시지 1건을 삭제 (에러 발생 시 롤백용)"""
        with self._get_connection() as conn:
            conn.execute(
                """
                DELETE FROM messages
                WHERE id = (
                    SELECT id FROM messages
                    WHERE session_id = ? AND role = ? AND content = ?
                    ORDER BY id DESC LIMIT 1
                )
                """,
                (self.session_id, role, content),
            )
            conn.commit()

    def reset(self):
        """현재 세션의 대화 기록을 DB에서 모두 삭제합니다."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
            conn.commit()

    def show_history(self):
        """현재까지의 대화 기록을 출력합니다 (디버깅용)."""
        print(f"[DB 파일] {self.db_path.resolve()}")
        print(f"[세션 ID] {self.session_id}")
        print(f"[system(instructions)] {self.system_prompt}")
        for msg in self.history:
            print(f"[{msg['role']}] {msg['content']}")


if __name__ == "__main__":
    chat = MultiTurnChat(max_history_turns=10, session_id="cli-session")

    print("=== 멀티턴 대화 챗봇 (Responses API + SQLite 저장) ===")
    print(f"DB 파일: {DB_PATH.name}")
    print("명령어: 'exit' 종료 / 'reset' 대화 초기화 / 'history' 대화 기록 보기\n")

    while True:
        user_input = input("사용자: ").strip()

        if user_input.lower() in ("exit", "quit", "종료"):
            print("대화를 종료합니다.")
            break
        elif user_input.lower() == "reset":
            chat.reset()
            print("대화 기록이 초기화되었습니다. (DB에서도 삭제됨)")
            continue
        elif user_input.lower() == "history":
            chat.show_history()
            continue
        elif not user_input:
            continue

        answer = chat.ask(user_input)
        print(f"어시스턴트: {answer}\n")


        #sqlite3 chat_history.db
        #.tables
        #.schema