import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")
    st.stop()

client = OpenAI(api_key=api_key)

# 메시지를 저장할 로컬 파일 경로
CHAT_HISTORY_PATH = Path(__file__).parent / "chat_history.json"


# ─────────────────────────────────────────────
# 로컬 파일 저장/불러오기 유틸
# ─────────────────────────────────────────────
def load_history_from_file() -> list[dict]:
    """로컬 JSON 파일에서 대화 기록을 불러온다. 파일이 없으면 빈 리스트 반환."""
    if CHAT_HISTORY_PATH.exists():
        try:
            with open(CHAT_HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_history_to_file(history: list[dict]) -> None:
    """대화 기록을 로컬 JSON 파일에 저장한다."""
    with open(CHAT_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


class MultiTurnChat:
    """
    멀티턴 대화를 관리하는 클래스 (Responses API 사용).
    self.history 리스트에 user/assistant 메시지를 누적하여 이전 맥락을 유지합니다.
    메시지 저장소는 메모리 리스트가 아니라 로컬 JSON 파일(chat_history.json)에 저장됩니다.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        max_history_turns: int | None = 10,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns

        # 메모리 리스트 대신, 로컬 파일에서 기존 대화 기록을 불러와서 시작
        self.history = load_history_from_file()

    def ask(self, user_input: str, temperature: float = 0.7, max_output_tokens: int = 1000) -> str:
        """사용자 입력을 받아 대화 기록에 추가하고, 모델 응답을 반환합니다."""
        self.history.append({"role": "user", "content": user_input})

        try:
            response = client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=self.history,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            answer = response.output_text

            self.history.append({"role": "assistant", "content": answer})

            self._trim_history()

            # 매 턴마다 로�ล 파일에 즉시 저장 (영속화)
            save_history_to_file(self.history)

            return answer

        except Exception as e:
            self.history.pop()
            return f"오류가 발생했습니다: {e}"

    def _trim_history(self):
        """최근 N턴(user+assistant 쌍)만 보존합니다."""
        if self.max_history_turns is None:
            return

        max_messages = self.max_history_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def reset(self):
        """대화 기록을 초기화하고, 로컬 파일도 함께 비웁니다."""
        self.history = []
        save_history_to_file(self.history)


# ─────────────────────────────────────────────
# Streamlit 앱
# ─────────────────────────────────────────────
st.set_page_config(page_title="멀티턴 챗봇 (파일 저장)", page_icon="💾")
st.title("💾 멀티턴 대화 챗봇 (로컬 파일 저장)")
st.caption(f"대화 기록이 `{CHAT_HISTORY_PATH.name}` 파일에 저장되어, 앱을 재시작해도 유지됩니다.")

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

    if st.button("🔄 대화 초기화 (파일도 삭제)", use_container_width=True):
        st.session_state.chat.reset()
        st.rerun()

# ── 세션 상태 초기화 (최초 1회만 실행) ────────────
# chat 객체 생성 시점에 로컬 파일에서 기존 기록을 자동으로 불러옵니다.
if "chat" not in st.session_state:
    st.session_state.chat = MultiTurnChat(
        model=model,
        system_prompt=system_prompt,
        max_history_turns=max_history_turns,
    )

st.session_state.chat.model = model
st.session_state.chat.system_prompt = system_prompt
st.session_state.chat.max_history_turns = max_history_turns

# ── 화면 표시: 로컬 파일(=chat.history)에서 직접 읽어와 렌더링 ──
# 별도의 messages 리스트를 두지 않고, chat.history를 그대로 화면 표시용으로 사용합니다.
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

# ── 디버깅용: 저장된 파일 경로 및 내용 확인 ───────
with st.expander("🔍 저장된 파일 내용 보기 (디버깅용)"):
    st.write(f"파일 경로: `{CHAT_HISTORY_PATH.resolve()}`")
    st.json(st.session_state.chat.history)

# load_history_from_file(): MultiTurnChat 객체가 생성될 때(즉, Streamlit 세션이 처음 시작될 때) chat_history.json 파일을 읽어서 self.history를 초기화합니다. 파일이 없으면 빈 리스트로 시작  
# save_history_to_file(): 사용자 질문에 답변할 때마다(ask() 호출 끝에) 현재까지의 전체 대화를 JSON으로 덮어써서 저장합니다.
# reset(): 메모리상의 history를 비우는 것뿐 아니라, 파일도 함께 빈 배열로 덮어써서 실제로 디스크에서도 기록이 삭제됩니다
# 파일 하나(chat_history.json)를 모든 세션이 공유합니다. 즉, 여러 브라우저 탭이나 여러 사용자가 동시에 접속하면 대화 기록이 서로 섞이게 됩니다. 만약 사용자별로 분리하고 싶다면, st.session_state에 세션 고유 ID를 만들어서 chat_history_{session_id}.json처럼 파일명을 분리해야 합니다.
# 여러 요청이 동시에 파일을 쓰면 경쟁 상태(race condition)가 생길 수 있습니다.