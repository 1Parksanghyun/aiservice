from openai import OpenAI
from dotenv import load_dotenv
import base64

load_dotenv()

client = OpenAI()

# 이미지 생성 요청
response = client.responses.create(
    model="gpt-6.3-astra",
    input="꽃이 가득한 정원에서 뛰어노는 귀여운 고양이를 그려주세요.",
    tools=[{"type": "image_generation"}],
    tool_choice={"type": "image_generation"}
)

# 생성된 이미지 추출 및 저장
for output in response.output:
    if output.type == "image_generation_call" and output.result:
        with open("cat.png", "wb") as f:
            f.write(base64.b64decode(output.result))

        print("이미지 생성 완료: cat.png")