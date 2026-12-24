# 하루마켓 — 실무 Multi-Agent 오케스트레이션 실습 폴더

온라인 쇼핑몰 **하루마켓**의 고객지원 창구를 멀티에이전트 시스템으로 완성하는 실습의 시작 폴더입니다.
**이 폴더가 프로젝트 폴더입니다.** 웹 교재의 각 장을 보며 이 안에 파일을 만들고, 교재의 코드를 복사해 붙여 넣고 실행합니다.

## 1. 이 폴더를 어디에 두나요

    Windows :  C:\Users\사용자명\Documents\haru-market
    macOS   :  /Users/사용자명/Documents/haru-market

- **문서(Documents) 폴더 안**에 둡니다. 바탕화면·다운로드 폴더는 피합니다.
- 폴더 이름(`haru-market`)은 그대로 둡니다. 교재의 모든 명령이 이 이름을 기준으로 적혀 있습니다.
- 압축을 풀었을 때 `haru-market` 안에 또 `haru-market`이 들어 있다면, 안쪽 폴더를 문서 폴더로 꺼냅니다.

## 2. 안에 무엇이 들어 있나요

```
haru-market/
├── config.py                (제공) 공통 설정 — API 키 읽기, Gemini 연결. 고치지 않아도 됩니다
├── data/
│   ├── products.csv                    상품 30종 (옵션·가격·재고·평점)
│   ├── customers.csv                   고객 20명 (하루클럽 등급·하루포인트)
│   ├── orders.csv                      주문 80건 (배송 상태·송장 포함)
│   ├── inquiries.csv                   상담 문의 로그 40건
│   ├── 하루마켓_반품교환환불정책.pdf     정책 문서 1 (12장부터)
│   ├── 하루마켓_멤버십정책.pdf           정책 문서 2 (12장부터)
│   └── 질문셋.md                        표준 질문 12개 — 요구사항이자 최종 검수 기준
├── app/
│   └── frontend/
│       ├── index.html                  고객 채팅 화면 (24장에서 사용)
│       └── admin.html                  상담원 화면 (24장에서 사용 — 승인·넘겨받은 문의)
├── .env.example             API 키를 넣을 파일의 양식
└── requirements.txt         설치할 라이브러리 목록
```

이 밖의 실습 파일(`lesson02_…py` ~ `lesson23_…py`, `haru_tools.py`, `haru_actions.py`,
`haru_agents.py`, `haru_supervisor.py`, `app/main.py`)은 교재를 보며 **직접 만들어 넣습니다.**
실행 중에 `chroma_db/`(13장)와 `memory_store/`(8장)가 자동으로 생깁니다.

> macOS의 Finder에서는 `.env.example`이 보이지 않습니다(점으로 시작하는 숨김 파일). 정상입니다.
> VS Code에서는 보입니다.

## 3. 무엇부터 하나요

웹 교재 **2장**을 순서대로 따라갑니다.
미니콘다·VS Code 설치 → 이 폴더를 VS Code로 열기 → `myenv` 가상환경 → 라이브러리 설치 → API 키

```bash
conda create -n myenv python=3.11 -y
conda activate myenv
pip install -r requirements.txt
cp .env.example .env        # 만든 .env 에 GOOGLE_API_KEY 입력 (https://aistudio.google.com/apikey)
python config.py            # 'API 키 : 찾음' 이 보이면 준비 완료
```

## 4. 한글 파일 이름이 깨져 보인다면

`data` 폴더의 PDF 이름이 깨져 보이면 반디집·7-Zip 같은 압축 프로그램으로 다시 풀어 보세요.
(이 파일은 UTF-8 이름으로 압축되어 있습니다)

## 5. 모델

기본 모델은 `gemini-3.8-flash` 입니다(`.env`의 `GEMINI_MODEL`로 교체 가능).

---
지은이  TechLead  macro@prag-ai.com
