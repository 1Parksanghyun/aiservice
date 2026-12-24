"""
OpenAI Audio Speech API (TTS) 실습 코드
────────────────────────────────────────────────────────
텍스트를 실제 음성(mp3 파일)으로 변환하는 최소 예제입니다.

1) 기본 변환 (텍스트 → mp3)
2) 목소리(voice) 여러 개를 바꿔가며 비교
3) instructions로 말투/톤 조절 (gpt-4o-mini-tts 전용)

실행하면 basic.mp3, voice_alloy.mp3, voice_nova.mp3, voice_onyx.mp3, styled.mp3 파일이 생성됩니다.

text_to_speech(text, filename, voice, model, instructions) : 핵심 함수. client.audio.speech.with_streaming_response.create(...)로 요청하고, response.stream_to_file(path)로 응답을 바로 mp3 파일에 저장합니다. with_streaming_response를 쓰면 응답이 오는 대로 스트리밍 저장되어 긴 텍스트에도 유리합니다.
main()에서 3단계로 체험
[1] 기본 변환 : 문장 하나를 alloy 목소리로 변환
[2] 여러 목소리 비교 : 같은 문장을 alloy, nova, onyx 세 목소리로 각각 생성해서 톤 차이를 직접 들어봄
[3] instructions로 말투 조절 : gpt-4o-mini-tts 모델 전용 기능으로, "따뜻하고 다정하게, 느리게 말해줘" 같은 지시를 텍스트와 별도로 줘서 같은 말이라도 감정/속도가 달라지는 걸 확인
"""

import os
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

OUTPUT_DIR = Path(__file__).parent


def text_to_speech(
    text: str,
    filename: str,
    voice: str = "alloy",
    model: str = "gpt-4o-mini-tts",
    instructions: str | None = None,
) -> Path:
    """텍스트를 음성 파일(mp3)로 변환해서 저장"""
    file_path = OUTPUT_DIR / filename

    # with_streaming_response를 쓰면 응답을 스트리밍으로 받아
    # 바로 파일에 저장할 수 있음 (큰 텍스트에도 유리)
    with client.audio.speech.with_streaming_response.create(
        model=model,
        voice=voice,
        input=text,
        instructions=instructions,   # tts-1 / tts-1-hd에는 적용 안 됨
        response_format="mp3",       # mp3, opus, aac, flac, wav, pcm 중 선택
    ) as response:
        response.stream_to_file(file_path)

    print(f"  → 저장됨: {file_path.name}")
    return file_path


def main():
    # ── 1) 기본 변환 ─────────────────────────────────────
    print("[1] 기본 텍스트 → 음성 변환")
    text_to_speech(
        text="안녕하세요, OpenAI의 음성 합성 API 실습입니다.",
        filename="basic.mp3",
        voice="alloy",
    )

    # ── 2) 여러 목소리(voice) 비교 ───────────────────────
    print("\n[2] 여러 목소리로 같은 문장 만들어보기")
    sample_text = "오늘 하루도 좋은 하루 되세요."
    voices_to_try = ["alloy", "nova", "onyx"]  # 그 외: echo, fable, shimmer 등
    for v in voices_to_try:
        text_to_speech(text=sample_text, filename=f"voice_{v}.mp3", voice=v)

    # ── 3) 말투/톤 지정 (gpt-4o-mini-tts 전용 instructions) ─
    print("\n[3] instructions로 말투 조절 (예: 차분하고 다정하게)")
    text_to_speech(
        text="조금 늦었지만 생일 축하해요!",
        filename="styled.mp3",
        voice="coral",
        instructions="따뜻하고 다정한 말투로, 조금 느리게 말해줘.",
    )

    print("\n완료! 생성된 mp3 파일들을 재생해서 목소리와 톤 차이를 비교해보세요.")


if __name__ == "__main__":
    main()