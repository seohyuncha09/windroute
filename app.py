from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xarray as xr
from streamlit_folium import st_folium

import asia_wind_route_interactive_hf as core


st.set_page_config(
    page_title="ERA5 바람장 항로 분석",
    page_icon="✈️",
    layout="wide",
)

st.title("ERA5 바람장 기반 항로 분석")
st.caption(
    "지도에서 출발지와 도착지를 지정한 뒤, 300·250·200 hPa의 바람을 모두 반영해 "
    "교육용 최적 항로를 비교합니다."
)


# 세션 상태: 지도 클릭으로 지정한 좌표와 마지막 계산 결과를 유지합니다.
if "start_point" not in st.session_state:
    st.session_state.start_point = core.DEFAULT_START
if "goal_point" not in st.session_state:
    st.session_state.goal_point = core.DEFAULT_GOAL
if "map_generation" not in st.session_state:
    st.session_state.map_generation = 0
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "analysis_meta" not in st.session_state:
    st.session_state.analysis_meta = None


@st.cache_resource(show_spinner="Hugging Face에서 ERA5 자료를 확인하는 중입니다...")
def load_dataset():
    """데이터를 첫 계산 때 불러오고, Streamlit 실행 중에는 재사용합니다."""
    data_path = core.download_era5_file()
    return xr.open_dataset(data_path)


def normalize_longitude(lon, lon_min_data, lon_max_data):
    if lon_min_data >= 0 and lon_max_data > 180:
        return lon % 360
    return ((lon + 180) % 360) - 180


def build_region(ds, start_input, goal_input):
    """두 지점 주변의 ERA5 격자 영역을 선택합니다."""
    lon_min_data = float(ds.longitude.min())
    lon_max_data = float(ds.longitude.max())

    start = (
        float(start_input[0]),
        normalize_longitude(float(start_input[1]), lon_min_data, lon_max_data),
    )
    goal = (
        float(goal_input[0]),
        normalize_longitude(float(goal_input[1]), lon_min_data, lon_max_data),
    )

    lat_data_min = float(ds.latitude.min())
    lat_data_max = float(ds.latitude.max())
    for label, point in (("출발지", start), ("도착지", goal)):
        if not (
            lat_data_min <= point[0] <= lat_data_max
            and lon_min_data <= point[1] <= lon_max_data
        ):
            raise ValueError(
                f"{label}가 ERA5 데이터 범위 밖입니다. "
                f"선택한 위치: 위도 {point[0]:.3f}°, 경도 {point[1]:.3f}°"
            )

    lat_min = max(
        min(start[0], goal[0]) - core.CORRIDOR_MARGIN_DEG,
        lat_data_min,
    )
    lat_max = min(
        max(start[0], goal[0]) + core.CORRIDOR_MARGIN_DEG,
        lat_data_max,
    )
    lon_min = max(
        min(start[1], goal[1]) - core.CORRIDOR_MARGIN_DEG,
        lon_min_data,
    )
    lon_max = min(
        max(start[1], goal[1]) + core.CORRIDOR_MARGIN_DEG,
        lon_max_data,
    )

    lat_values = ds.latitude.values
    if lat_values[0] > lat_values[-1]:
        region = ds.sel(
            latitude=slice(lat_max, lat_min),
            longitude=slice(lon_min, lon_max),
        )
    else:
        region = ds.sel(
            latitude=slice(lat_min, lat_max),
            longitude=slice(lon_min, lon_max),
        )

    lats = region.latitude.values
    lons = region.longitude.values
    if len(lats) < 2 or len(lons) < 2:
        raise ValueError(
            "선택한 두 지점 사이의 ERA5 격자가 충분하지 않습니다. "
            "지도에서 조금 더 가까운 위치를 선택해 주세요."
        )

    bounds = (lat_min, lat_max, lon_min, lon_max)
    return region, start, goal, lats, lons, bounds


def make_selection_map():
    """Folium 지도와 현재 출발·도착 마커를 만듭니다."""
    start = st.session_state.start_point
    goal = st.session_state.goal_point
    center = ((start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2)

    m = folium.Map(
        location=center,
        zoom_start=4,
        tiles="OpenStreetMap",
        control_scale=True,
        prefer_canvas=True,
    )

    folium.Marker(
        location=start,
        tooltip="출발지",
        popup=f"출발지<br>{start[0]:.4f}, {start[1]:.4f}",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(m)
    folium.Marker(
        location=goal,
        tooltip="도착지",
        popup=f"도착지<br>{goal[0]:.4f}, {goal[1]:.4f}",
        icon=folium.Icon(color="red", icon="flag", prefix="fa"),
    ).add_to(m)
    return m


def make_result_figure(result, level, show_speed, show_arrows):
    lats = result["lats"]
    lons = result["lons"]
    u = result["u"]
    v = result["v"]
    start = result["start"]
    goal = result["goal"]
    route = result["route"]
    bounds = result["bounds"]
    lat_min, lat_max, lon_min, lon_max = bounds

    speed = np.sqrt(u**2 + v**2)
    fig = go.Figure()
    stride = core.WIND_STRIDE
    lat_sample = lats[::stride]
    lon_sample = lons[::stride]
    u_sample = u[::stride, ::stride]
    v_sample = v[::stride, ::stride]
    speed_sample = speed[::stride, ::stride]

    if show_speed:
        fig.add_trace(
            go.Scattergeo(
                lon=np.tile(lon_sample, len(lat_sample)),
                lat=np.repeat(lat_sample, len(lon_sample)),
                mode="markers",
                marker=dict(
                    size=7,
                    color=speed_sample.ravel(),
                    colorscale="Turbo",
                    cmin=0,
                    cmax=max(40, float(np.nanpercentile(speed, 98))),
                    opacity=0.32,
                    colorbar=dict(title="풍속<br>m/s"),
                    showscale=True,
                ),
                name="풍속",
                customdata=np.column_stack(
                    [u_sample.ravel(), v_sample.ravel()]
                ),
                hovertemplate=(
                    "위도 %{lat:.2f}°<br>"
                    "경도 %{lon:.2f}°<br>"
                    "풍속 %{marker.color:.1f} m/s<br>"
                    "U %{customdata[0]:.1f} m/s<br>"
                    "V %{customdata[1]:.1f} m/s"
                    "<extra></extra>"
                ),
            )
        )

    if show_arrows:
        arrow_lon, arrow_lat = [], []
        for i in range(0, len(lats), stride):
            for j in range(0, len(lons), stride):
                uu = float(u[i, j])
                vv = float(v[i, j])
                lat = float(lats[i])
                lon = float(lons[j])
                scale = 0.10
                dlat = vv * scale / 20.0
                dlon = uu * scale / (
                    20.0 * max(0.25, np.cos(np.radians(lat)))
                )
                arrow_lon.extend([lon - dlon / 2, lon + dlon / 2, None])
                arrow_lat.extend([lat - dlat / 2, lat + dlat / 2, None])

        fig.add_trace(
            go.Scattergeo(
                lon=arrow_lon,
                lat=arrow_lat,
                mode="lines",
                line=dict(color="#263238", width=1),
                name="바람 방향",
                hoverinfo="skip",
            )
        )

    direct = core.great_circle_points(start, goal)
    fig.add_trace(
        go.Scattergeo(
            lon=[point[1] for point in direct],
            lat=[point[0] for point in direct],
            mode="lines",
            line=dict(color="#555555", width=3, dash="dash"),
            name="기준 대권항로",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=[point[1] for point in route],
            lat=[point[0] for point in route],
            mode="lines",
            line=dict(color="#d62728", width=4),
            name=f"{level} hPa 최적항로",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=[start[1], goal[1]],
            lat=[start[0], goal[0]],
            mode="markers+text",
            marker=dict(
                size=11,
                color=["#00a58a", "#e45756"],
                line=dict(color="white", width=1),
            ),
            text=["출발", "도착"],
            textposition="top right",
            name="출발·도착",
        )
    )

    fig.update_layout(
        title=f"ERA5 바람장 및 항로 비교 — {level} hPa",
        geo=dict(
            scope="asia",
            projection_type="mercator",
            showland=True,
            landcolor="#f1eee6",
            showocean=True,
            oceancolor="#dcecf5",
            showcoastlines=True,
            showcountries=True,
            center=dict(
                lat=(start[0] + goal[0]) / 2,
                lon=(start[1] + goal[1]) / 2,
            ),
            lataxis=dict(range=[lat_min, lat_max]),
            lonaxis=dict(range=[lon_min, lon_max]),
        ),
        height=700,
        margin=dict(l=10, r=10, t=60, b=20),
        legend=dict(orientation="h", y=-0.08),
    )
    return fig


st.subheader("1. 지도에서 출발지와 도착지 지정")
st.write(
    "먼저 아래에서 지정할 지점을 선택한 다음, 지도에서 원하는 위치를 클릭해 줘. "
    "초록색은 출발지, 빨간색은 도착지야."
)

selection_target = st.radio(
    "지금 지정할 위치",
    options=["출발지", "도착지"],
    horizontal=True,
    key="map_selection_target",
)

map_state = st_folium(
    make_selection_map(),
    key=f"route_selection_map_{st.session_state.map_generation}",
    height=520,
    use_container_width=True,
    returned_objects=["last_clicked"],
)

# 키를 매 클릭마다 바꿔 이전 클릭이 다시 적용되는 것을 방지합니다.
clicked = map_state.get("last_clicked") if isinstance(map_state, dict) else None
if clicked and "lat" in clicked and "lng" in clicked:
    point = (round(float(clicked["lat"]), 4), round(float(clicked["lng"]), 4))
    if selection_target == "출발지":
        st.session_state.start_point = point
    else:
        st.session_state.goal_point = point
    st.session_state.analysis_results = None
    st.session_state.analysis_meta = None
    st.session_state.map_generation += 1
    st.rerun()

coord_col1, coord_col2 = st.columns(2)
with coord_col1:
    st.markdown("**출발지 좌표**")
    st.code(f"위도 {st.session_state.start_point[0]:.4f}°\n경도 {st.session_state.start_point[1]:.4f}°")
with coord_col2:
    st.markdown("**도착지 좌표**")
    st.code(f"위도 {st.session_state.goal_point[0]:.4f}°\n경도 {st.session_state.goal_point[1]:.4f}°")

reset_col, calc_col = st.columns([1, 3])
with reset_col:
    if st.button("기본 위치로 초기화", use_container_width=True):
        st.session_state.start_point = core.DEFAULT_START
        st.session_state.goal_point = core.DEFAULT_GOAL
        st.session_state.analysis_results = None
        st.session_state.analysis_meta = None
        st.session_state.map_generation += 1
        st.rerun()
with calc_col:
    calculate = st.button(
        "세 기압면 모두 계산하기",
        type="primary",
        use_container_width=True,
    )

if calculate:
    try:
        ds = load_dataset()
        if "valid_time" not in ds.sizes:
            raise ValueError("데이터에 valid_time 차원이 없습니다.")
        if core.TIME_INDEX >= ds.sizes["valid_time"]:
            raise IndexError("설정된 분석 시각이 데이터 시간 범위를 벗어났습니다.")

        selected_time = pd.to_datetime(
            ds.valid_time.values[core.TIME_INDEX], utc=True
        )
        region, start, goal, lats, lons, bounds = build_region(
            ds,
            st.session_state.start_point,
            st.session_state.goal_point,
        )

        available_pressure_levels = [
            int(value) for value in region.pressure_level.values
        ]
        results = {}
        failures = {}
        direct_points = core.great_circle_points(start, goal)
        direct_distance_km = sum(
            core.distance_bearing(a, b)[0]
            for a, b in zip(direct_points[:-1], direct_points[1:])
        ) / 1000.0

        with st.spinner("300·250·200 hPa 항로를 차례대로 계산하고 있습니다..."):
            for level in core.PRESSURE_LEVELS:
                if level not in available_pressure_levels:
                    failures[level] = "이 기압면의 자료가 NetCDF 파일에 없습니다."
                    continue
                try:
                    u = region.u.isel(valid_time=core.TIME_INDEX).sel(
                        pressure_level=level
                    ).values
                    v = region.v.isel(valid_time=core.TIME_INDEX).sel(
                        pressure_level=level
                    ).values

                    if np.isnan(u).any() or np.isnan(v).any():
                        raise ValueError("바람 자료에 결측치가 포함되어 있습니다.")

                    route = core.dijkstra_time_route(
                        lats, lons, u, v, start, goal
                    )
                    distance_km, time_hours = core.path_metrics(
                        route, u, v, lats, lons
                    )
                    if not np.isfinite(time_hours):
                        raise RuntimeError("예상 비행 시간을 계산할 수 없습니다.")

                    results[level] = {
                        "lats": lats,
                        "lons": lons,
                        "u": u,
                        "v": v,
                        "start": start,
                        "goal": goal,
                        "route": route,
                        "bounds": bounds,
                        "distance_km": distance_km,
                        "time_hours": time_hours,
                        "direct_distance_km": direct_distance_km,
                    }
                except Exception as level_error:
                    failures[level] = str(level_error)

        if not results:
            message = "\n".join(
                f"{level} hPa: {reason}" for level, reason in failures.items()
            )
            raise RuntimeError(
                "세 기압면에서 모두 경로를 계산하지 못했습니다.\n" + message
            )

        st.session_state.analysis_results = results
        st.session_state.analysis_meta = {
            "selected_time": selected_time,
            "failures": failures,
            "start": start,
            "goal": goal,
        }

    except Exception as exc:
        st.error(f"계산 중 문제가 발생했습니다: {exc}")


# 계산이 끝난 뒤에만 기압면 선택기를 보여 줍니다.
if st.session_state.analysis_results:
    results = st.session_state.analysis_results
    meta = st.session_state.analysis_meta
    successful_levels = [
        level for level in core.PRESSURE_LEVELS if level in results
    ]

    st.divider()
    st.subheader("2. 계산 결과")
    st.caption(
        f"분석 시각: {meta['selected_time']:%Y-%m-%d %H:%M UTC} · "
        "세 기압면 계산 결과가 저장되어 있어 선택만 바꾸면 바로 비교할 수 있어."
    )

    result_level = st.radio(
        "확인할 기압면",
        options=successful_levels,
        format_func=lambda value: f"{value} hPa",
        horizontal=True,
        key="result_pressure_level",
    )

    if meta["failures"]:
        for failed_level, reason in meta["failures"].items():
            st.warning(f"{failed_level} hPa 계산 실패: {reason}")

    selected_result = results[result_level]
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("최적항로 거리", f"{selected_result['distance_km']:,.1f} km")
    metric2.metric("예상 비행 시간", f"{selected_result['time_hours']:.2f} 시간")
    metric3.metric(
        "기준 대권항로 거리",
        f"{selected_result['direct_distance_km']:,.1f} km",
    )

    toggle_col1, toggle_col2 = st.columns(2)
    with toggle_col1:
        show_speed = st.toggle("풍속 표시", value=True, key="show_speed_result")
    with toggle_col2:
        show_arrows = st.toggle("풍향 표시", value=True, key="show_arrows_result")

    fig = make_result_figure(
        selected_result,
        result_level,
        show_speed,
        show_arrows,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"기압면: {result_level} hPa · "
        f"경로점: {len(selected_result['route'])}개 · "
        "풍속 색상은 약 32% 투명도로 표시됩니다."
    )

    summary_rows = []
    for level in successful_levels:
        item = results[level]
        summary_rows.append(
            {
                "기압면(hPa)": level,
                "최적항로 거리(km)": round(item["distance_km"], 2),
                "예상 시간(h)": round(item["time_hours"], 3),
                "기준 대권항로 거리(km)": round(
                    item["direct_distance_km"], 2
                ),
                "분석 시각(UTC)": str(meta["selected_time"]),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    st.download_button(
        "세 기압면 결과 CSV 다운로드",
        data=summary_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="wind_route_summary_all_levels.csv",
        mime="text/csv",
    )
else:
    st.info(
        "지도에서 출발지와 도착지를 지정한 뒤 **세 기압면 모두 계산하기**를 눌러 줘. "
        "기압면 선택은 계산이 끝난 결과 화면에 나타나."
    )

st.divider()
st.caption(
    "주의: 한 시각의 바람을 비행 내내 고정한 교육용 단순 모델입니다. "
    "실제 항공 운항·항법에 사용할 수 없습니다."
)
