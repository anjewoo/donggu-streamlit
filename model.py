"""Distance-based greedy maximum coverage for proposed bin sites."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"


def load_data():
    food = pd.read_csv(DATA / "광주 동구 음식점 위경도.csv", encoding="cp949")
    food = food.rename(columns={"y_axis": "위도", "x_axis": "경도"})
    bus = pd.read_csv(DATA / "donggu_bus_stops_20261109(1).csv", encoding="utf-8-sig")
    if food[["위도", "경도"]].isna().any().any() or bus[["위도", "경도"]].isna().any().any():
        raise ValueError("음식점 또는 정류장 좌표가 비어 있습니다.")
    hourly = json.loads((DATA / "donggu_floating_population_2026_09_hourly(1).json").read_text(encoding="utf-8-sig"))
    movement = pd.read_excel(DATA / "동구_인구이동보고_202610.xlsx", header=None)
    names = movement.loc[movement[1] == "시, 군, 구(읍면동)"].iloc[0]
    counts = movement.loc[movement[1] == "금월말인구수"].iloc[0]
    population = pd.DataFrame(
        [(name, int(str(counts[i]).replace(",", ""))) for i, name in names.items()
         if i >= 6 and isinstance(name, str) and name.endswith("동")],
        columns=["행정동", "월말 인구"],
    )
    return food, bus, hourly, population


def distances(a, b):
    lat_a, lon_a = np.radians(a).T
    lat_b, lon_b = np.radians(b).T
    h = np.sin((lat_a[:, None] - lat_b) / 2) ** 2
    h += np.cos(lat_a[:, None]) * np.cos(lat_b) * np.sin((lon_a[:, None] - lon_b) / 2) ** 2
    return 12_742_000 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def prepare(food, bus):
    coords = ["위도", "경도"]
    candidates = bus.drop_duplicates(coords).reset_index(drop=True)
    demand = pd.concat([food[coords], bus[coords]], ignore_index=True).to_numpy()
    sites = candidates[coords].to_numpy()
    return candidates, demand, distances(sites, demand), distances(sites, sites)


def optimize(prepared, food_count, existing, limit, radius, spacing, food_share):
    candidates, demand, demand_dist, site_dist = prepared
    weights = np.r_[
        np.full(food_count, food_share / food_count),
        np.full(len(demand) - food_count, (1 - food_share) / (len(demand) - food_count)),
    ]
    within = demand_dist <= radius
    eligible = np.ones(len(candidates), dtype=bool)
    covered = np.zeros(len(demand), dtype=bool)
    if len(existing):
        covered = (distances(existing, demand) <= radius).any(axis=0)
        eligible &= ~(distances(existing, candidates[["위도", "경도"]].to_numpy()) < max(1, spacing)).any(axis=0)
    baseline = covered.copy()
    rows = []
    for rank in range(1, limit + 1):
        gains = np.einsum("ij,j->i", within, weights * ~covered)
        gains[~eligible] = -1
        best = int(gains.argmax())
        if gains[best] <= 0:
            break
        newly_covered = within[best] & ~covered
        row = candidates.loc[best, ["정류장명", "정류장번호", "위도", "경도"]].to_dict()
        covered |= within[best]
        rows.append({"순위": rank, **row,
                     "신규 음식점": int(newly_covered[:food_count].sum()),
                     "신규 정류장": int(newly_covered[food_count:].sum()),
                     "커버율 증가(%p)": round(100 * gains[best], 2),
                     "누적 커버율(%)": round(100 * weights[covered].sum(), 2)})
        eligible &= site_dist[best] >= spacing
        eligible[best] = False
    columns = ["순위", "정류장명", "정류장번호", "위도", "경도", "신규 음식점",
               "신규 정류장", "커버율 증가(%p)", "누적 커버율(%)"]
    return pd.DataFrame(rows, columns=columns), baseline, covered, weights
