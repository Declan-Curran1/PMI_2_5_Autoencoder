from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm


# --------------------------------------------------------------------------------------
# Basic dataset utilities
# --------------------------------------------------------------------------------------


def count_csv_rows(path: Path) -> int:
    """Count data rows in a CSV without loading into memory (excludes header)."""
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        # Subtract header if present
        return max(sum(1 for _ in handle) - 1, 0)


def load_ancona_dataframe(path: Path) -> pd.DataFrame:
    """Load and pre-sort the Ancona dataset."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.rename(columns={"Date": "timestamp"})
    df = df.dropna(subset=["station_name"]).copy()
    df["station_name"] = df["station_name"].astype(str)
    df = df.sort_values(["timestamp", "station_name"]).reset_index(drop=True)
    station_ids, station_categories = pd.factorize(df["station_name"], sort=True)
    df["station_id"] = station_ids.astype(int)
    unique_ts = df["timestamp"].astype("int64").to_numpy()
    # Factorize timestamps to contiguous idx based on chronological order
    time_ids, _ = pd.factorize(unique_ts, sort=True)
    df["time_idx"] = time_ids.astype(int)
    return df


def infer_feature_columns(
    df: pd.DataFrame,
    exclude: Optional[Iterable[str]] = None,
) -> List[str]:
    """Infer numeric feature columns for model input."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_set = {
        "station_id",
        "time_idx",
        "Latitude",
        "Longitude",
        "id",
    }
    if exclude:
        exclude_set.update(exclude)
    return [c for c in numeric_cols if c not in exclude_set]


def fill_stationwise_missing(df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Forward/backward fill missing values per-station, then global mean fill."""
    filled = df.copy()
    # Forward/backward fill per station along chronological order
    ordered = filled.sort_values(["station_id", "timestamp"])
    filled_values = ordered.groupby("station_id")[feature_columns].transform(
        lambda g: g.ffill().bfill()
    )
    filled.loc[ordered.index, feature_columns] = filled_values.to_numpy()
    # Fallback to global column means for any remaining gaps
    col_means = filled[feature_columns].mean()
    filled[feature_columns] = filled[feature_columns].fillna(col_means)
    return filled


def station_coordinates(df: pd.DataFrame) -> np.ndarray:
    """Return station coordinates array shaped (num_stations, 2) with [lat, lon]."""
    coords = (
        df[["station_id", "Latitude", "Longitude"]]
        .drop_duplicates("station_id")
        .sort_values("station_id")
    )
    return coords[["Latitude", "Longitude"]].to_numpy(dtype=np.float32)


def build_knn_edge_index(coords: np.ndarray, k: int = 4) -> torch.Tensor:
    """Construct undirected KNN edges from station coordinates."""
    num_nodes = coords.shape[0]
    edge_set = set()
    for i in range(num_nodes):
        distances = np.linalg.norm(coords[i] - coords, axis=1)
        nearest = np.argsort(distances)[1 : k + 1]
        for j in nearest:
            edge_set.add((int(i), int(j)))
            edge_set.add((int(j), int(i)))
    # Convert to tensor
    if not edge_set:
        raise ValueError("Edge set is empty; verify station coordinates.")
    edge_index = torch.tensor(list(edge_set), dtype=torch.long).t().contiguous()
    return edge_index


@dataclass
class FeatureScaler:
    """Simple z-score scaler that keeps tensors on device as needed."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, feature_columns: Sequence[str]) -> "FeatureScaler":
        values = df[feature_columns].to_numpy(dtype=np.float32)
        mean = torch.from_numpy(values.mean(axis=0))
        std = torch.from_numpy(values.std(axis=0))
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        return cls(mean=mean, std=std)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)

    def to(self, device: torch.device) -> "FeatureScaler":
        return FeatureScaler(mean=self.mean.to(device), std=self.std.to(device))


def _build_feature_matrix(
    subset: pd.DataFrame,
    feature_columns: Sequence[str],
    num_nodes: int,
) -> np.ndarray:
    """Create a dense [num_nodes, num_features] matrix for one timestep."""
    mat = np.zeros((num_nodes, len(feature_columns)), dtype=np.float32)
    station_ids = subset["station_id"].to_numpy(dtype=np.int64)
    mat[station_ids] = subset[feature_columns].to_numpy(dtype=np.float32)
    return mat


def _extract_pm25(
    subset: pd.DataFrame,
    pm25_column: str,
    num_nodes: int,
) -> np.ndarray:
    values = np.zeros((num_nodes,), dtype=np.float32)
    if pm25_column not in subset.columns:
        raise KeyError(f"Column '{pm25_column}' not found in dataframe.")
    station_ids = subset["station_id"].to_numpy(dtype=np.int64)
    values[station_ids] = subset[pm25_column].to_numpy(dtype=np.float32)
    return values


def build_reconstruction_graphs(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    pm25_column: str,
    edge_index: torch.Tensor,
    scaler: FeatureScaler,
    coords: np.ndarray,
) -> List[Data]:
    """Create per-timestep Data objects for the reconstruction experiment."""
    num_nodes = coords.shape[0]
    pos_tensor = torch.from_numpy(coords)
    graphs: List[Data] = []
    grouped = df.groupby("time_idx", sort=True)

    for time_idx, subset in tqdm(grouped, desc="Building reconstruction graphs", unit="step"):
        raw_matrix = _build_feature_matrix(subset, feature_columns, num_nodes)
        scaled = scaler.transform(torch.from_numpy(raw_matrix))
        pm25_values = _extract_pm25(subset, pm25_column, num_nodes)

        data = Data(
            x=scaled,
            edge_index=edge_index,
        )
        data.raw_x = torch.from_numpy(raw_matrix)
        data.pm25 = torch.from_numpy(pm25_values).unsqueeze(-1)
        data.pos = pos_tensor.clone()
        data.time_idx = torch.tensor([time_idx], dtype=torch.long)
        # Capture representative timestamp for reference (as string to avoid numpy issues)
        data.timestamp = subset["timestamp"].iloc[0].isoformat()
        graphs.append(data)

    return graphs


def build_prediction_pairs(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    pm25_column: str,
    edge_index: torch.Tensor,
    scaler: FeatureScaler,
    coords: np.ndarray,
) -> List[Data]:
    """Create per-timestep Data objects for next-timestep prediction."""
    num_nodes = coords.shape[0]
    pos_tensor = torch.from_numpy(coords)
    graphs: List[Data] = []

    unique_times = sorted(df["time_idx"].unique())
    for idx in tqdm(range(len(unique_times) - 1), desc="Building prediction pairs", unit="pair"):
        t_curr = unique_times[idx]
        t_next = unique_times[idx + 1]
        subset_curr = df.loc[df["time_idx"] == t_curr]
        subset_next = df.loc[df["time_idx"] == t_next]

        raw_curr = _build_feature_matrix(subset_curr, feature_columns, num_nodes)
        scaled_curr = scaler.transform(torch.from_numpy(raw_curr))
        pm25_next = _extract_pm25(subset_next, pm25_column, num_nodes)

        data = Data(
            x=scaled_curr,
            edge_index=edge_index,
            y=torch.from_numpy(pm25_next).unsqueeze(-1),
        )
        data.raw_x = torch.from_numpy(raw_curr)
        data.next_pm25 = torch.from_numpy(pm25_next).unsqueeze(-1)
        data.pos = pos_tensor.clone()
        data.time_idx = torch.tensor([t_curr], dtype=torch.long)
        data.target_time_idx = torch.tensor([t_next], dtype=torch.long)
        data.timestamp = subset_curr["timestamp"].iloc[0].isoformat()
        data.next_timestamp = subset_next["timestamp"].iloc[0].isoformat()
        graphs.append(data)

    return graphs


# --------------------------------------------------------------------------------------
# Time slicing helpers
# --------------------------------------------------------------------------------------


def time_index_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Return a helper dataframe mapping time_idx -> timestamp."""
    mapping = (
        df[["time_idx", "timestamp"]]
        .drop_duplicates("time_idx")
        .sort_values("time_idx")
        .reset_index(drop=True)
    )
    return mapping


def resolve_period_indices(
    df: pd.DataFrame,
    start: Optional[str],
    end: Optional[str],
) -> List[int]:
    """Resolve a [start, end) period defined by timestamp or integer strings into time indices."""
    if start is None and end is None:
        return []

    lookup = time_index_lookup(df)
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None

    if start is not None:
        if str(start).isdigit():
            start_idx = int(start)
        else:
            start_ts = pd.to_datetime(start)
            mask = lookup["timestamp"] >= start_ts
            start_candidates = lookup.loc[mask, "time_idx"]
            start_idx = int(start_candidates.iloc[0]) if not start_candidates.empty else None

    if end is not None:
        if str(end).isdigit():
            end_idx = int(end)
        else:
            end_ts = pd.to_datetime(end)
            mask = lookup["timestamp"] >= end_ts
            end_candidates = lookup.loc[mask, "time_idx"]
            end_idx = int(end_candidates.iloc[0]) if not end_candidates.empty else None

    if start_idx is None and end_idx is None:
        return []

    all_indices = lookup["time_idx"].to_list()
    selected: List[int] = []
    for idx in all_indices:
        if start_idx is not None and idx < start_idx:
            continue
        if end_idx is not None and idx >= end_idx:
            break
        selected.append(int(idx))
    return selected


@dataclass
class TimeSplit:
    train: List[int]
    test: List[int]


def split_time_indices(
    df: pd.DataFrame,
    train_ratio: float,
    train_period: Optional[Tuple[Optional[str], Optional[str]]] = None,
    test_period: Optional[Tuple[Optional[str], Optional[str]]] = None,
) -> TimeSplit:
    """Create time index splits honoring optional explicit periods."""
    all_indices = sorted(df["time_idx"].unique().tolist())
    if not all_indices:
        raise ValueError("No time indices found in dataframe.")

    if train_period is not None and any(train_period):
        train_indices = resolve_period_indices(df, train_period[0], train_period[1])
    else:
        split_cut = int(len(all_indices) * train_ratio)
        split_cut = max(split_cut, 1)
        train_indices = all_indices[:split_cut]

    if test_period is not None and any(test_period):
        test_indices = resolve_period_indices(df, test_period[0], test_period[1])
    else:
        train_set = set(train_indices)
        test_indices = [idx for idx in all_indices if idx not in train_set]

    if not test_indices:
        raise ValueError("Test indices resolved to empty list; adjust split configuration.")

    return TimeSplit(train=train_indices, test=test_indices)


def filter_graphs_by_indices(graphs: Sequence[Data], allowed: Sequence[int]) -> List[Data]:
    """Filter Data objects by allowed time_idx list."""
    allowed_set = set(int(idx) for idx in allowed)
    return [g for g in graphs if int(g.time_idx.item()) in allowed_set]


def select_period_graphs(
    graphs: Sequence[Data],
    df: pd.DataFrame,
    start: Optional[str],
    end: Optional[str],
) -> List[Data]:
    """Filter graphs by a timestamp/int based period definition."""
    indices = resolve_period_indices(df, start, end)
    if not indices:
        return []
    return filter_graphs_by_indices(graphs, indices)


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------


def compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(pred - target)).item())


def ensure_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    return tensor.to(device)


# --------------------------------------------------------------------------------------
# Visualization helpers
# --------------------------------------------------------------------------------------


def inverse_distance_heatmap(
    positions: np.ndarray,
    values: np.ndarray,
    grid_shape: Tuple[int, int],
    power: float = 2.0,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Simple IDW interpolation helper returning (grid, extent)."""
    lat = positions[:, 0]
    lon = positions[:, 1]
    grid_h, grid_w = grid_shape
    grid_lat = np.linspace(lat.min(), lat.max(), grid_h)
    grid_lon = np.linspace(lon.min(), lon.max(), grid_w)
    grid = np.zeros((grid_h, grid_w), dtype=np.float32)

    eps = 1e-6
    for i, gy in enumerate(grid_lat):
        dy = gy - lat
        for j, gx in enumerate(grid_lon):
            dx = gx - lon
            dist_sq = dx * dx + dy * dy + eps
            weights = 1.0 / np.power(dist_sq, power / 2.0)
            grid[i, j] = np.sum(weights * values) / np.sum(weights)

    extent = (grid_lon.min(), grid_lon.max(), grid_lat.min(), grid_lat.max())
    return grid, extent


def draw_graph_overlay(ax: Any, positions: np.ndarray, edge_index: torch.Tensor, color: str = "white") -> None:
    """Overlay graph edges on a matplotlib axis."""
    plotted = set()
    edge_array = edge_index.t().cpu().numpy()
    for src, dst in edge_array:
        key = tuple(sorted((int(src), int(dst))))
        if key in plotted:
            continue
        plotted.add(key)
        xs = [positions[src, 1], positions[dst, 1]]
        ys = [positions[src, 0], positions[dst, 0]]
        ax.plot(xs, ys, color=color, alpha=0.4, linewidth=0.8)
