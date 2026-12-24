import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="st.dataframe 실습", page_icon="📊", layout="wide")
st.title("📊 st.dataframe() 실습")

# ─────────────────────────────────────────────
# 실습용 샘플 데이터 생성
# ─────────────────────────────────────────────
np.random.seed(42)

df = pd.DataFrame({
    "이름": ["김철수", "이영희", "박민수", "최지은", "정다인", "홍길동", "강수진", "윤태오"],
    "부서": ["개발", "마케팅", "개발", "디자인", "영업", "개발", "마케팅", "디자인"],
    "나이": [28, 34, 41, 26, 39, 31, 45, 29],
    "연봉(만원)": [4200, 3800, 5500, 3600, 4900, 4400, 6100, 3900],
    "입사일": pd.to_datetime([
        "2021-03-15", "2019-07-01", "2015-11-20", "2022-01-10",
        "2018-05-23", "2020-09-01", "2012-02-14", "2023-04-05",
    ]),
    "만족도": np.random.uniform(2.5, 5.0, 8).round(1),
    "프로필": [
        "https://api.dicebear.com/7.x/avataaars/svg?seed=1",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=2",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=3",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=4",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=5",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=6",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=7",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=8",
    ],
})

# ─────────────────────────────────────────────
# 실습 1: 기본 사용법
# ─────────────────────────────────────────────
st.header("1️⃣ 기본 사용법")
st.write("아무 옵션 없이 DataFrame을 그대로 출력하면, 정렬·검색·컬럼 크기 조절이 되는 인터랙티브 테이블이 됩니다.")
st.dataframe(df)


# ─────────────────────────────────────────────
# 실습 2: 크기 및 행 인덱스 조절
# ─────────────────────────────────────────────
st.header("2️⃣ 크기 / 인덱스 설정")
st.write("`width`, `height`로 테이블 크기를, `hide_index`로 왼쪽 인덱스 컬럼 표시 여부를 조절합니다.")
st.dataframe(
    df,
    width="stretch",   # 컨테이너 너비에 맞춤 (구버전은 use_container_width=True)
    height=250,
    hide_index=True,
)


# ─────────────────────────────────────────────
# 실습 3: column_config로 컬럼별 표시 방식 지정
# ─────────────────────────────────────────────
st.header("3️⃣ 컬럼별 표시 방식 지정 (column_config)")
st.write("숫자는 진행 막대(ProgressColumn)로, 이미지 URL은 실제 이미지(ImageColumn)로, 날짜는 형식을 지정해서 보여줄 수 있습니다.")

st.dataframe(
    df,
    hide_index=True,
    width="stretch",
    column_config={
        "프로필": st.column_config.ImageColumn("프로필", help="직원 아바타"),
        "연봉(만원)": st.column_config.NumberColumn(
            "연봉(만원)",
            format="%,d 만원",
        ),
        "만족도": st.column_config.ProgressColumn(
            "만족도",
            min_value=0,
            max_value=5,
            format="%.1f",
        ),
        "입사일": st.column_config.DateColumn(
            "입사일",
            format="YYYY년 MM월 DD일",
        ),
        "부서": st.column_config.TextColumn("부서"),
    },
)


# ─────────────────────────────────────────────
# 실습 4: 특정 컬럼만 선택해서 보여주기 + 정렬 기본값
# ─────────────────────────────────────────────
st.header("4️⃣ 컬럼 선택 및 정렬")
st.write("`column_order`로 표시할 컬럼과 순서를 지정할 수 있습니다. 테이블 헤더를 클릭하면 사용자가 직접 정렬도 가능합니다.")

st.dataframe(
    df,
    hide_index=True,
    width="stretch",
    column_order=["이름", "부서", "연봉(만원)", "만족도"],
)


# ─────────────────────────────────────────────
# 실습 5: 스타일링 (조건부 서식)
# ─────────────────────────────────────────────
st.header("5️⃣ 조건부 서식 (Styler 적용)")
st.write("Pandas Styler를 적용하면 셀 배경색 등 조건부 서식도 표현할 수 있습니다.")


def highlight_high_salary(val):
    """연봉 5000 이상이면 배경색 강조"""
    color = "#ffe6b3" if val >= 5000 else ""
    return f"background-color: {color}"


styled_df = df[["이름", "부서", "연봉(만원)", "만족도"]].style.map(
    highlight_high_salary, subset=["연봉(만원)"]
)

st.dataframe(styled_df, hide_index=True, width="stretch")


# ─────────────────────────────────────────────
# 실습 6: 행 선택 기능 (on_select)
# ─────────────────────────────────────────────
st.header("6️⃣ 행 선택 기능")
st.write("`on_select='rerun'`을 설정하면 사용자가 체크박스로 행을 선택할 수 있고, 선택 결과를 앱에서 활용할 수 있습니다.")

event = st.dataframe(
    df,
    hide_index=True,
    width="stretch",
    on_select="rerun",
    selection_mode="multi-row",
)

selected_rows = event.selection.rows
if selected_rows:
    st.write("✅ 선택된 행:")
    st.dataframe(df.iloc[selected_rows], hide_index=True, width="stretch")
else:
    st.info("테이블에서 행을 선택해보세요 (왼쪽 체크박스 클릭).")

