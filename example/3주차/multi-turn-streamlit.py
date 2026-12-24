"""
st.session_state.chat: MultiTurnChat 인스턴스를 세션 상태에 저장해서, 사용자가 메시지를 입력할 때마다 Streamlit이 스크립트를 처음부터 다시 실행해도 대화 객체(및 history)가 사라지지 않고 유지됩니다.
st.session_state.messages: 화면에 채팅 버블을 그리기 위한 별도 리스트입니다. chat.history와 내용은 거의 같지만, 화면 렌더링용으로 명확히 분리했습니다.
사이드바 설정: 모델, 시스템 프롬프트, temperature, 최대 토큰, 히스토리 보존 턴 수를 실시간으로 조정할 수 있고, 값이 바뀌면 st.session_state.chat의 속성에 즉시 반영됩니다.
st.chat_message / st.chat_input: Streamlit의 채팅 전용 컴포넌트로, ChatGPT 스타일의 UI(역할별 아이콘, 입력창 고정 위치 등)를 기본 제공합니다.
st.spinner: 응답 생성 중임을 사용자에게 시각적으로 알려줍니다.
대화 초기화 버튼: chat.reset()으로 MultiTurnChat의 내부 히스토리를 비우고, 화면 표시용 messages도 함께 초기화한 뒤 st.rerun()으로 화면을 새로고침합니다.
디버깅용 expander: 실제로 Responses API에 전달되는 history 리스트(system 제외, user/assistant만)를 JSON으로 펼쳐볼 수 있어, 원래 콘솔의 show_history() 기능을 대체합니다.
"""
import os
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")
    st.stop()

client = OpenAI(api_key=api_key)


class MultiTurnChat:
    """
    멀티턴 대화를 관리하는 클래스 (Responses API 사용).
    self.history 리스트에 user/assistant 메시지를 누적하여 이전 맥락을 유지합니다.
    system 메시지는 대화 기록이 아니라 instructions 파라미터로 매 호출 시 별도 전달됩니다.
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
        self.history = []  # system 메시지는 여기 포함하지 않음 (instructions로 별도 전달)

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

            # assistant 응답도 히스토리에 추가해야 다음 턴에서 맥락이 유지됩니다.
            self.history.append({"role": "assistant", "content": answer})

            self._trim_history()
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
        """대화 기록을 초기화합니다."""
        self.history = []


# ─────────────────────────────────────────────
# Streamlit 앱
# ─────────────────────────────────────────────
st.set_page_config(page_title="멀티턴 챗봇 (Responses API)", page_icon="💬")
st.title("💬 멀티턴 대화 챗봇")
st.caption("OpenAI Responses API 기반")

# ── 사이드바: 설정 ──────────────────────────────
with st.sidebar:
    st.header("⚙️ 설정")

    model = st.selectbox(
        "모델",
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        index=0,
    )

    system_prompt = st.text_area(
        "시스템 프롬프트",
        value="당신은 친절하고 정확한 답변을 제공하는 AI 어시스턴트입니다.",
        height=100,
    )

    temperature = st.slider("temperature", 0.0, 1.5, 0.7, 0.1)
    max_output_tokens = st.slider("max_output_tokens", 100, 4000, 1000, 100)
    max_history_turns = st.slider("보존할 최근 대화 턴 수", 1, 30, 10, 1)

    st.divider()

    if st.button("🔄 대화 초기화", use_container_width=True):
        st.session_state.chat.reset()
        st.session_state.messages = []
        st.rerun()

# ── 세션 상태 초기화 (최초 1회만 실행됨) ──────────
if "chat" not in st.session_state:
    st.session_state.chat = MultiTurnChat(
        model=model,
        system_prompt=system_prompt,
        max_history_turns=max_history_turns,    
    )
    st.session_state.messages = []  # 화면 표시용 (chat.history와 별개로 유지)

# 사이드바에서 값이 바뀌면 최신 설정을 반영
st.session_state.chat.model = model
st.session_state.chat.system_prompt = system_prompt
st.session_state.chat.max_history_turns = max_history_turns

# ── 기존 대화 내용 렌더링 ────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── 사용자 입력 처리 ─────────────────────────────
user_input = st.chat_input("메시지를 입력하세요...")

if user_input:
    # 사용자 메시지 화면에 표시 + 저장
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 모델 응답 생성 + 화면에 표시
    with st.chat_message("assistant"):
        with st.spinner("답변 생성 중..."):
            answer = st.session_state.chat.ask(
                user_input,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

# ── 디버깅용: 실제 API에 전달되는 history 확인 ───
with st.expander("🔍 대화 기록(history) 원본 보기 (디버깅용)"):
    st.json(st.session_state.chat.history)