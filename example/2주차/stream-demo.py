# Response API에서 스트리밍 처리 단위는 event 
# 텍스트 추출: event.delta
# 텍스트 이벤트 구분 : event.type 확인
# 응답 완료 확인 : response.completed 이벤트
# 멀티턴 대화 :  previous_response_id 또는 직접 히스토리 관리
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요."
    )

client = OpenAI(api_key=api_key)

MODEL = "gpt-5.6-luna"


# ─────────────────────────────────────────────
# 실습 1: 기본 스트리밍 출력
# ─────────────────────────────────────────────
def basic_streaming(prompt: str, model: str = MODEL):
    """
    stream=True로 요청하면 응답이 이벤트 단위로 전달됩니다.
    response.output_text.delta 이벤트에서 텍스트를 추출합니다.
    """

    print(f"\n[질문] {prompt}")
    print("[답변] ", end="", flush=True)

    full_response = ""

    with client.responses.create(
        model=model,
        input=prompt,
        stream=True,
    ) as stream:

        for event in stream:

            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
                full_response += event.delta

    print()

    return full_response


# ─────────────────────────────────────────────
# 실습 2: 스트리밍 응답 시간 측정
# ─────────────────────────────────────────────
def streaming_with_timing(prompt: str, model: str = MODEL):
    """
    첫 번째 텍스트 응답까지 걸린 시간(TTFT)과
    전체 응답 완료 시간을 측정합니다.
    """

    print(f"\n[질문] {prompt}")

    start_time = time.perf_counter()
    first_token_time = None
    full_response = ""

    with client.responses.create(
        model=model,
        input=prompt,
        stream=True,
    ) as stream:

        print("[답변] ", end="", flush=True)

        for event in stream:

            if event.type == "response.output_text.delta":

                if event.delta:

                    if first_token_time is None:
                        first_token_time = (
                            time.perf_counter() - start_time
                        )

                    print(event.delta, end="", flush=True)
                    full_response += event.delta

    total_time = time.perf_counter() - start_time

    if first_token_time is not None:
        print(
            f"\n\n 첫 토큰까지 걸린 시간(TTFT): "
            f"{first_token_time:.2f}초"
        )
    else:
        print("\n\n 텍스트 응답이 없습니다.")

    print(f" 전체 응답 완료 시간: {total_time:.2f}초")

    return full_response


# ─────────────────────────────────────────────
# 실습 3: 스트리밍 + 멀티턴 대화
# ─────────────────────────────────────────────
class StreamingChat:
    """
    previous_response_id를 사용하여 이전 대화를 유지합니다.
    응답 완료 이벤트에서 response.id를 저장하는 것이 핵심입니다.
    """

    def __init__(
        self,
        model: str = MODEL,
        system_prompt: str = "당신은 친절한 AI 어시스턴트입니다."
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.previous_response_id = None

    def ask_stream(self, user_input: str):

        full_response = ""
        completed_response_id = None

        print(f"\n사용자: {user_input}")
        print("어시스턴트: ", end="", flush=True)

        try:
            with client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=user_input,
                previous_response_id=self.previous_response_id,
                store=True,
                stream=True,
            ) as stream:

                for event in stream:

                    # 텍스트 스트리밍 출력
                    if event.type == "response.output_text.delta":

                        print(event.delta, end="", flush=True)
                        full_response += event.delta

                    # 응답 완료 시 Response ID 확인
                    elif event.type == "response.completed":

                        completed_response_id = event.response.id

                    # 응답 실패 또는 미완료 처리
                    elif event.type in (
                        "response.failed",
                        "response.incomplete",
                        "error",
                    ):
                        raise RuntimeError(
                            f"응답 처리 실패: {event.type}"
                        )

            # 정상적으로 응답이 완료되었는지 확인
            if completed_response_id is None:
                raise RuntimeError("응답이 정상적으로 완료되지 않았습니다.")

            # 다음 요청에서 사용할 Response ID 저장
            self.previous_response_id = completed_response_id

            print()

            return full_response

        except Exception as e:
            print(f"\n오류가 발생했습니다: {e}")
            return None

    def reset(self):
        """대화 초기화"""
        self.previous_response_id = None
        print("대화가 초기화되었습니다.")


# ─────────────────────────────────────────────
# 실습 4: 스트리밍 이벤트 원본 구조 확인
# ─────────────────────────────────────────────
def inspect_raw_chunks(
    prompt: str,
    model: str = MODEL,
    max_chunks: int = 5
):
    """
    스트리밍 이벤트의 실제 구조를 확인하는 함수입니다.
    처음 N개의 이벤트를 JSON 형태로 출력합니다.
    """

    print(f"\n[이벤트 구조 확인] '{prompt}'")
    print(f"처음 {max_chunks}개의 이벤트만 출력")

    with client.responses.create(
        model=model,
        input=prompt,
        stream=True,
    ) as stream:

        for i, event in enumerate(stream):

            if i >= max_chunks:
                print("... (이하 생략)")
                break

            print(f"\n[event {i}]")
            print(f"type: {event.type}")

            # 이벤트 객체를 JSON 문자열로 변환
            print(event.model_dump_json(indent=2))


# ─────────────────────────────────────────────
# 메인 프로그램
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # 실습 1: 기본 스트리밍
    print("=" * 60)
    print("[실습 1] 기본 스트리밍 출력")
    print("=" * 60)

    basic_streaming(
        "파이썬으로 피보나치 수열을 구하는 방법을 설명해줘."
    )

    # 실습 2: TTFT 측정
    print("\n" + "=" * 60)
    print("[실습 2] 스트리밍 응답 시간 측정")
    print("=" * 60)

    streaming_with_timing(
        "우주의 기원에 대해 3문장으로 설명해줘."
    )

    # 실습 3: 멀티턴 + 스트리밍
    print("\n" + "=" * 60)
    print("[실습 3] 멀티턴 대화 + 스트리밍")
    print("=" * 60)

    chat = StreamingChat()

    chat.ask_stream("내 이름은 영희야. 기억해줘.")
    chat.ask_stream("내 이름이 뭐라고 했지?")

    # 실습 4: 이벤트 원본 구조 확인
    print("\n" + "=" * 60)
    print("[실습 4] 스트리밍 이벤트 원본 구조 확인")
    print("=" * 60)

    inspect_raw_chunks(
        "안녕하세요라고 인사해줘.",
        max_chunks=10
    )