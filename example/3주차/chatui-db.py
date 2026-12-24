#get_db_connection()	@st.cache_resource	SQLite 커넥션 객체 자체를 세션/재실행 간에 재사용해야 하는 "리소스"이기 때문
#앱이 여러 번 재실행돼도(위젯 클릭마다) 매번 새 커넥션을 열지 않고 기존 커넥션을 그대로 재사용합니다.
#load_history_cached()	@st.cache_data	반환값이 단순 **리스트(데이터)**이고, 같은 (db_path, session_id, version) 조합이면 매번 DB를 다시 조회할 필요가 없기 때문
#load_history_cached(): 인자로 session_id뿐 아니라 **version**을 받습니다. 메시지가 추가/삭제되지 않는 한 version이 그대로이므로, 화면을 여러 번 다시 그릴 때도 DB에 매번 SELECT를 날리지 않고 캐시된 리스트를 재사용합니다.
#msg_version (캐시 무효화 트리거): _insert_message(), _delete_last_message(), reset()처럼 실제로 DB 내용이 바뀌는 지점마다 st.session_state.msg_version을 1씩 올립니다. 그러면 다음 history 조회 시 version 값이 달라져 cache_data가 캐시를 버리고 DB를 다시 읽습니다
#session_id (세션별 분리): uuid.uuid4()로 브라우저 세션마다 고유 ID를 발급해서, 같은 DB 파일을 쓰더라도 사용자(세션)별로 대화가 섞이지 않도록 했습니다.
#디버깅 expander: id(conn)을 출력해서 커넥션이 실제로 재사용되고 있는지, msg_version으로 캐시 무효화 시점을 눈으로 확인할 수 있게 했습니다.
#st.session_state.chat은 여전히 세션마다 별도 객체지만, 내부의 self.conn은 cache_resource 덕분에 모든 세션이 동일한 SQLite 커넥션을 공유합니다
import os
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")
    st.stop()

client = OpenAI(api_key=api_key)

DB_PATH = Path(__file__).parent / "chat_history.db"


# ─────────────────────────────────────────────
# 리소스 캐싱: DB 커넥션 (모든 세션이 하나의 커넥션 객체를 공유)
# ─────────────────────────────────────────────
@st.cache_resource
def get_db_connection(db_path: str) -> sqlite3.Connection:
    """
    DB 커넥션은 '살아있는 리소스'이므로 cache_resource를 사용합니다.
    앱이 여러 번 재실행돼도(위젯 조작 등) 동일한 커넥션 객체가 재사용됩니다.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_session_id
        ON messages (session_id)
    """)
    conn.commit()
    return conn


# ─────────────────────────────────────────────
# 데이터 캐싱: 대화 기록 조회 결과
# version이 바뀔 때만 실제로 DB를 다시 조회하고, 그 전에는 캐시된 리스트를 재사용
# ─────────────────────────────────────────────
@st.cache_data
def load_history_cached(db_path: str, session_id: str, version: int) -> list[dict]:
    """
    대화 기록(리스트)은 '값(데이터)'이므로 cache_data를 사용합니다.
    version 인자가 바뀌지 않으면 DB 조회 없이 캐시된 결과를 그대로 반환합니다.
    (메시지가 추가/삭제될 때마다 version을 올려서 캐시를 무효화합니다.)
    """
    conn = get_db_connection(db_path)
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


class MultiTurnChat:
    """
    멀티턴 대화를 관리하는 클래스 (Responses API 사용).
    - 메시지 저장소: SQLite (cache_resource로 캐싱된 커넥션 재사용)
    - 대화 조회: cache_data로 캐싱 (session_state의 version 값으로 무효화 시점 제어)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
        db_path: Path = DB_PATH,
        session_id: str = "default",
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        self.db_path = db_path
        self.session_id = session_id
        self.conn = get_db_connection(str(self.db_path))  # 캐싱된 커넥션 재사용

    @property
    def history(self) -> list[dict]:
        """cache_data를 통해 현재 세션의 전체 대화 기록을 가져옵니다."""
        version = st.session_state.get("msg_version", 0)
        return load_history_cached(str(self.db_path), self.session_id, version)

    def _insert_message(self, role: str, content: str) -> None:
        self.conn.execute(
            """
            INSERT INTO messages (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (self.session_id, role, content, datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()
        # 메시지가 바뀌었으니 다음 history 조회부터는 캐시를 무효화
        st.session_state.msg_version = st.session_state.get("msg_version", 0) + 1

    def _delete_last_message(self, role: str, content: str) -> None:
        self.conn.execute(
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
        self.conn.commit()
        st.session_state.msg_version = st.session_state.get("msg_version", 0) + 1

    def ask(self, user_input: str, temperature: float = 0.7, max_output_tokens: int = 1000) -> str:
        """사용자 입력을 DB에 저장하고, 모델 응답을 받아 DB에 저장 후 반환합니다."""
        self._insert_message("user", user_input)

        try:
            current_history = self._get_trimmed_history()

            response = client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=current_history,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            answer = response.output_text

            self._insert_message("assistant", answer)
            return answer

        except Exception as e:
            self._delete_last_message("user", user_input)
            return f"오류가 발생했습니다: {e}"

    def _get_trimmed_history(self) -> list[dict]:
        """최근 N턴(user+assistant 쌍)만 API에 전달 (DB에는 전체 기록이 계속 보존됨)"""
        full_history = self.history
        if self.max_history_turns is None:
            return full_history

        max_messages = self.max_history_turns * 2
        return full_history[-max_messages:]

    def reset(self):
        """현재 세션의 대화 기록을 DB에서 모두 삭제합니다."""
        self.conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
        self.conn.commit()
        st.session_state.msg_version = st.session_state.get("msg_version", 0) + 1


# ─────────────────────────────────────────────
# Streamlit 앱
# ─────────────────────────────────────────────
st.set_page_config(page_title="멀티턴 챗봇 (SQLite + Cache)", page_icon="💬")
st.title("💬 멀티턴 대화 챗봇")
st.caption("Responses API + SQLite 저장소 + cache_resource/cache_data 적용")

# ── 세션별 고유 ID 발급 (브라우저 세션마다 독립된 대화) ──
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "msg_version" not in st.session_state:
    st.session_state.msg_version = 0

# ── 사이드바: 설정 ──────────────────────────────
with st.sidebar:
    st.header("⚙️ 설정")

    model = st.selectbox("모델", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    system_prompt = st.text_area(
        "시스템 프롬프트",
        value="당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        height=100,
    )
    temperature = st.slider("temperature", 0.0, 1.5, 0.7, 0.1)
    max_output_tokens = st.slider("max_output_tokens", 100, 4000, 1000, 100)
    max_history_turns = st.slider("보존할 최근 대화 턴 수", 1, 30, 10, 1)

    st.divider()
    st.caption(f"세션 ID: `{st.session_state.session_id[:8]}...`")

    if st.button("🔄 대화 초기화", use_container_width=True):
        st.session_state.chat.reset()
        st.rerun()

    st.divider()
    if st.button("🧹 캐시 초기화 (디버깅용)", use_container_width=True):
        load_history_cached.clear()
        st.success("cache_data 캐시를 비웠습니다.")

# ── chat 객체 생성 (세션당 1회) ──────────────────
if "chat" not in st.session_state:
    st.session_state.chat = MultiTurnChat(
        model=model,
        system_prompt=system_prompt,
        max_history_turns=max_history_turns,
        session_id=st.session_state.session_id,
    )

st.session_state.chat.model = model
st.session_state.chat.system_prompt = system_prompt
st.session_state.chat.max_history_turns = max_history_turns

# ── 기존 대화 렌더링 (cache_data로 캐싱된 조회 결과 사용) ──
for msg in st.session_state.chat.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── 사용자 입력 처리 ─────────────────────────────
user_input = st.chat_input("메시지를 입력하세요...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("답변 생성 중..."):
            answer = st.session_state.chat.ask(
                user_input,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        st.markdown(answer)

# ── 디버깅용: DB / 캐시 상태 확인 ────────────────
with st.expander("🔍 저장소 / 캐시 상태 확인 (디버깅용)"):
    st.write(f"DB 파일 경로: `{DB_PATH.resolve()}`")
    st.write(f"현재 msg_version (캐시 무효화 기준): **{st.session_state.msg_version}**")
    st.write(f"DB 커넥션 객체 id (재사용 확인용): **{id(st.session_state.chat.conn)}**")
    st.json(st.session_state.chat.history)