pip install -r requirements.txt
cp .env.example .env   # OPENAI_API_KEY 입력
uvicorn main:app --reload