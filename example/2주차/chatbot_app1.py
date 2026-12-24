"""
OpenAI API + Streamlit 간단한 챗봇 실습

실행 방법:
1. pip install streamlit openai
2. 터미널에서: streamlit run chatbot_app.py
3. 브라우저가 자동으로 열리며 챗봇 화면이 나타납니다.
"""
import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

# .env 파일에서 환경변수를 불러옵니다.
load_dotenv()

# 환경변수에서 API 키를 읽어옵니다.
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )



# ────────────────────────────────
# 1. 페이지 기본 설정
# ────────────────────────────────
st.set_page_config(page_title="OpenAI 챗봇", page_icon="💬")
st.title("💬 OpenAI + Streamlit 챗봇")
st.caption("OpenAI API와 Streamlit을 연동한 간단한 챗봇 실습 예제입니다.")

# ────────────────────────────────
# 2. 사이드바: API 키 입력 및 옵션
# ────────────────────────────────
with st.sidebar:
    st.header("설정")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="환경변수 OPENAI_API_KEY가 설정되어 있다면 비워두어도 됩니다.",
    )
    model_name = st.selectbox(
        "모델 선택",
        options=["gpt-4o-mini", "gpt-5.6-luna" ],
        index=0,
    )
    system_prompt = st.text_area(
        "시스템 프롬프트",
        value="당신은 친절하고 간결하게 답변하는 한국어 AI 어시스턴트입니다.",
        height=100,
    )
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

# ────────────────────────────────
# 3. OpenAI 클라이언트 생성
# ────────────────────────────────
# api_key를 입력하지 않으면 환경변수 OPENAI_API_KEY를 자동으로 사용합니다.
client = OpenAI(api_key=api_key) if api_key else OpenAI()
 
# ────────────────────────────────
# 4. 대화 이력 초기화 (세션 상태 사용)
# ────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# 기존 대화 내용을 화면에 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ────────────────────────────────
# 5. 사용자 입력 처리
# ────────────────────────────────
user_input = st.chat_input("메시지를 입력하세요...")

if user_input:
    # (1) 사용자 메시지를 화면 및 이력에 추가
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # (2) OpenAI API 호출 (스트리밍 응답)
    with st.chat_message("assistant"):
        try:
            # API에 보낼 메시지 구성: 시스템 프롬프트 + 전체 대화 이력
            api_messages = [{"role": "system", "content": system_prompt}]
            api_messages += st.session_state.messages

            stream = client.chat.completions.create(
                model=model_name,
                messages=api_messages,
                stream=True,
            )

            # 스트리밍 응답을 실시간으로 화면에 출력
            response_text = st.write_stream(
                chunk.choices[0].delta.content or ""
                for chunk in stream
                if chunk.choices[0].delta.content is not None
            )

        except Exception as e:
            response_text = f"오류가 발생했습니다: {e}"
            st.error(response_text)

    # (3) 어시스턴트 응답을 이력에 추가
    st.session_state.messages.append({"role": "assistant", "content": response_text})