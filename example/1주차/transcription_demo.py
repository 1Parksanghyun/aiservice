"""
OpenAI Audio Transcriptions API 실습 코드
────────────────────────────────────────────────────────
음성/오디오 파일을 텍스트로 변환(Speech-to-Text)하는 최소 예제입니다.

1) 기본 변환 (텍스트만 받기)
2) 상세 변환 (구간별 타임스탬프까지 받기 - verbose_json)

지원 오디오 포맷: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm
(파일 크기 제한: 25MB)

transcribe_simple(file_path) : client.audio.transcriptions.create(model="gpt-4o-transcribe", file=오디오파일)로 가장 단순하게 텍스트만 뽑아냅니다. transcript.text에 변환 결과가 들어있습니다.
transcribe_verbose(file_path) : model="whisper-1", response_format="verbose_json"으로 호출하면, 전체 텍스트뿐 아니라 감지된 언어, 오디오 전체 길이, 구간별(segment) 타임스탬프까지 받아볼 수 있습니다. (참고: verbose_json은 현재 whisper-1에서만 지원되고, gpt-4o-transcribe 계열은 json 포맷만 지원합니다.)
main()에서 두 방식을 순서대로 실행해서 "단순 텍스트 변환" vs "타임스탬프 포함 상세 변환"의 차이를 바로 비교

 
"""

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

AUDIO_FILE_PATH = "sample_audio.mp3"  # 여기에 본인의 오디오 파일 경로를 넣으세요


def transcribe_simple(file_path: str) -> str:
    """오디오 파일을 텍스트로만 간단히 변환"""
    with open(file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="gpt-4o-transcribe",  # 최신 고품질 모델 (다른 옵션: "whisper-1")
            file=audio_file,
        )
    return transcript.text


def transcribe_verbose(file_path: str):
    """구간별 타임스탬프, 언어 감지 등 상세 정보까지 함께 변환
    (verbose_json 포맷은 현재 whisper-1 모델에서만 지원됨)"""
    with open(file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
        )
    return transcript


def main():
    if not os.path.exists(AUDIO_FILE_PATH):
        print(f"⚠️  '{AUDIO_FILE_PATH}' 파일이 없습니다. "
              f"실습용 mp3/wav 파일을 프로젝트 폴더에 넣고 AUDIO_FILE_PATH를 확인하세요.")
        return

    # ── 1) 기본 변환 ─────────────────────────────────────
    print("[1] 기본 텍스트 변환 (gpt-4o-transcribe)")
    text = transcribe_simple(AUDIO_FILE_PATH)
    print(f"  → 변환 결과: {text}\n")

    # ── 2) 상세 변환 (타임스탬프 포함) ───────────────────
    print("[2] 상세 변환 (whisper-1, verbose_json)")
    verbose = transcribe_verbose(AUDIO_FILE_PATH)
    print(f"  감지된 언어: {verbose.language}")
    print(f"  전체 길이  : {verbose.duration}초")
    print(f"  전체 텍스트: {verbose.text}\n")

    print("  구간별 타임스탬프:")
    for seg in verbose.segments:
        start, end, seg_text = seg.start, seg.end, seg.text.strip()
        print(f"    [{start:6.2f}s ~ {end:6.2f}s] {seg_text}")


if __name__ == "__main__":
    main()