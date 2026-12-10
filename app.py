from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import load_data, optimize, prepare

st.set_page_config(page_title="광주 동구 쓰레기통 입지 최적화", page_icon="📍", layout="wide")
st.markdown("""
<style>
.stApp {background:#f4f8f7;}
[data-testid="stSidebar"] {background:#e7f0ed;}
[data-testid="stMetric"] {background:white; border:1px solid #dbe7e3; border-radius:14px; padding:16px;}
[data-testid="stHeader"] {background:transparent;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def analysis_data():
    food, bus, hourly, population = load_data()
    return food, bus, hourly, population, prepare(food, bus)


def read_bins(raw):
    for encoding in ("utf-8-sig", "cp949"):
        try:
            bins = pd.read_csv(BytesIO(raw), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("UTF-8 또는 CP949 CSV를 사용해 주세요.")
    if not {"위도", "경도"}.issubset(bins.columns):
        raise ValueError("CSV에 위도, 경도 열이 필요합니다.")
    bins = bins[["위도", "경도"]].apply(pd.to_numeric, errors="coerce")
    valid = bins["위도"].between(34.9, 35.3) & bins["경도"].between(126.7, 127.1)
    if not valid.all():
        raise ValueError("비어 있거나 광주 인근 범위를 벗어난 좌표가 있습니다.")
    return bins.drop_duplicates().to_numpy()


def make_map(food, bus, sites, existing, selected, radius, show_food, show_bus):
    fig = go.Figure()
    if show_food:
        fig.add_trace(go.Scattermap(lat=food["위도"], lon=food["경도"], text=food["주소"],
                                   hovertemplate="%{text}<extra>음식점</extra>", name="음식점",
                                   marker=dict(size=5, color="#ed9a44", opacity=0.55)))
    if show_bus:
        fig.add_trace(go.Scattermap(lat=bus["위도"], lon=bus["경도"], text=bus["정류장명"],
                                   hovertemplate="%{text}<extra>정류장</extra>", name="정류장",
                                   marker=dict(size=7, color="#527c9c", opacity=0.75)))
    if len(existing):
        fig.add_trace(go.Scattermap(lat=existing[:, 0], lon=existing[:, 1],
                                   hovertemplate="기존 쓰레기통<extra></extra>", name="기존 쓰레기통",
                                   marker=dict(size=12, color="#8447a3")))
    if selected is not None:
        point = sites.iloc[selected - 1]
        lat, lon = point["위도"], point["경도"]
        angle = np.linspace(0, 2 * np.pi, 101)
        fig.add_trace(go.Scattermap(
            lat=lat + np.degrees(radius * np.sin(angle) / 6_371_000),
            lon=lon + np.degrees(radius * np.cos(angle) / (6_371_000 * np.cos(np.radians(lat)))),
            mode="lines", fill="toself", fillcolor="rgba(0,117,92,0.14)",
            line=dict(color="#00755c", width=2), name="선택 입지 반경", hoverinfo="skip"))
    if len(sites):
        fig.add_trace(go.Scattermap(
            lat=sites["위도"], lon=sites["경도"], text=sites["정류장명"],
            customdata=sites[["순위", "신규 음식점", "신규 정류장"]],
            hovertemplate="%{customdata[0]}순위 · %{text}<br>신규 음식점 %{customdata[1]}곳<br>신규 정류장 %{customdata[2]}곳<extra></extra>",
            marker=dict(size=[19 if rank == selected else 13 for rank in sites["순위"]], color="#00755c"),
            name="추천 입지"))
    lat = float(sites.iloc[selected - 1]["위도"]) if selected is not None else 35.128
    lon = float(sites.iloc[selected - 1]["경도"]) if selected is not None else 126.933
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=lat, lon=lon),
                               zoom=14 if selected is not None else 11.3),
                      height=555, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01))
    return fig


food, bus, hourly, population, prepared = analysis_data()
st.title("광주 동구 쓰레기통 입지 최적화")
st.caption("음식점과 버스정류장을 기반으로 신규 설치 후보와 예상 커버리지를 비교합니다.")

with st.sidebar:
    st.header("설치 시나리오")
    limit = st.slider("신규 설치 수", 1, 30, 8, format="%d개")
    radius = st.slider("서비스 반경 (m)", 50, 500, 200, step=25)
    spacing = st.slider("최소 설치 간격 (m)", 0, 500, 150, step=25)
    share = st.slider("음식점 수요 비중", 0, 100, 65, format="%d%%")
    st.caption(f"정류장 수요 비중 {100-share}%")
    st.divider()
    st.subheader("기존 쓰레기통")
    upload = st.file_uploader("위도·경도 열이 있는 CSV", type="csv")
    st.download_button("CSV 양식 다운로드", "위도,경도\n".encode("utf-8-sig"), "existing_bins_template.csv")
    existing = np.empty((0, 2))
    if upload:
        try:
            existing = read_bins(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    st.caption(f"기존 쓰레기통 {len(existing)}곳 반영" if len(existing) else "신규 설치만 비교하는 시나리오")

sites, baseline, covered, weights = optimize(prepared, len(food), existing, limit, radius, spacing, share / 100)
base = 100 * weights[baseline].sum()
after = 100 * weights[covered].sum()
a, b, c, d = st.columns(4)
a.metric("추천 입지", f"{len(sites)}곳", f"요청 {limit}곳", delta_color="off")
b.metric("가중 커버율", f"{after:.1f}%", f"+{after-base:.1f}%p")
c.metric("반경 내 음식점", f"{covered[:len(food)].sum():,} / {len(food):,}")
d.metric("반경 내 정류장", f"{covered[len(food):].sum():,} / {len(bus):,}")
if len(sites) < limit:
    st.info("설정한 간격과 반경에서 추가로 커버할 수요가 있는 후보를 모두 선택했습니다.")

map_tab, population_tab, source_tab = st.tabs(["추천 지도", "인구 현황", "자료 및 산정 방법"])
with map_tab:
    left, middle, right = st.columns([2, 1, 1])
    with left:
        labels = dict(zip(sites["순위"], sites["정류장명"]))
        selected = st.selectbox("서비스 반경 표시", [None, *labels],
                                format_func=lambda n: "전체 추천 입지" if n is None else f"{n}순위 · {labels[n]}")
    with middle:
        show_food = st.checkbox("음식점 표시", True)
    with right:
        show_bus = st.checkbox("정류장 표시", True)
    st.plotly_chart(make_map(food, bus, sites, existing, selected, radius, show_food, show_bus),
                    width="stretch", config={"scrollZoom": True})
    st.subheader("추천 입지 목록")
    st.dataframe(sites, hide_index=True, width="stretch")
    st.download_button("추천 결과 CSV 다운로드", sites.to_csv(index=False).encode("utf-8-sig"),
                       "donggu_recommended_bins.csv", "text/csv", disabled=sites.empty)

with population_tab:
    hourly_df = pd.DataFrame(hourly["records"])
    peak = hourly_df.loc[hourly_df["floating_population"].idxmax()]
    st.subheader("동구 시간대별 유동인구 · 2026년 9월")
    st.metric("유동인구 최다 시간대", peak["time_slot"], f"{peak['floating_population']:,}명", delta_color="off")
    st.line_chart(hourly_df.rename(columns={"time_slot": "시간대", "floating_population": "유동인구"}),
                  x="시간대", y="유동인구", color="#00755c")
    st.caption("광주 빅데이터 통합플랫폼 · SKT 제공 · 중복 포함 · 공공누리 제4유형 (첨부 메타데이터 기준)")
    st.subheader("행정동별 월말 인구 · 2026년 10월")
    st.bar_chart(population, x="행정동", y="월말 인구", color="#408b7c")
    st.caption("첨부 동구 인구이동보고서(1호) · 금월말인구수")

with source_tab:
    st.subheader("추천 계산")
    st.markdown("""
- 첨부 정류장 240건의 좌표를 신규 설치 후보로 사용합니다. 같은 좌표는 후보에서 한 번만 사용합니다.
- 각 후보의 직선거리 반경 안에 들어오는 음식점과 정류장을 계산합니다. 음식점과 정류장에 각각 설정한 총 가중치를 해당 자료의 전체 건수로 나눠 건별 가중치를 부여합니다.
- 기존 쓰레기통이 커버하는 지점을 먼저 반영하고, 매 단계 새로 커버하는 가중 수요가 가장 큰 후보를 선택합니다. 최소 설치 간격은 기존 쓰레기통과 신규 추천 입지 모두에 적용합니다.
- 유동인구는 동구 전체 시간대별 집계이며, 월말 인구는 행정동 집계입니다. 두 자료는 인구 현황 탭에 표시합니다.
- 음식점·정류장 건수는 잠재 수요 지표입니다. 설치 위치를 확정할 때는 보행 경로, 보도 폭과 현장 설치 가능 여부를 확인해야 합니다.
""")
    st.subheader("입력 자료")
    st.markdown("""
- 정류장 · 국토교통부 전국 버스정류장 위치정보의 동구 추출본 · 2026-11-09. [공공데이터포털](https://www.data.go.kr/data/15067528/fileData.do)
- 음식점 · 첨부 좌표 CSV · 제공기관과 기준일은 파일에서 확인되지 않음.
- 유동인구 · 첨부 JSON 메타데이터에 기재된 광주 빅데이터 통합플랫폼(SK텔레콤 제공). [광주 빅데이터 통합플랫폼](https://bigdata.jeonnam-gwangju.go.kr/usr/main/goMain.rd)
- 월말 인구 · 첨부 광주광역시 동구 인구이동보고서(1호) · 2026년 10월 기준.
- 지도 배경 · CARTO / OpenStreetMap.
""")
