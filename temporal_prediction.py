from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm import tqdm

try:
    from .pipeline_utils import (
        FeatureScaler,
        build_knn_edge_index,
        build_prediction_pairs,
        count_csv_rows,
        fill_stationwise_missing,
        draw_graph_overlay,
        filter_graphs_by_indices,
        infer_feature_columns,
        inverse_distance_heatmap,
        load_ancona_dataframe,
        select_period_graphs,
        split_time_indices,
        station_coordinates,
    )
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from pipeline_utils import (  # type: ignore
        FeatureScaler,
        build_knn_edge_index,
        build_prediction_pairs,
        count_csv_rows,
        fill_stationwise_missing,
        draw_graph_overlay,
        filter_graphs_by_indices,
        infer_feature_columns,
        inverse_distance_heatmap,
        load_ancona_dataframe,
        select_period_graphs,
        split_time_indices,
        station_coordinates,
    )


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


ANCONA_CSV = Path("../ancona.csv")
ATHENS_CSV = Path("../athens.csv")
OUTPUT_DIR = Path(".")
MODEL_PATH = OUTPUT_DIR / "temporal_gcn_predictor.pt"
PLOT_PATH = OUTPUT_DIR / "temporal_prediction_triptych.png"

PM25_COLUMN = "PM2.5"

TRAIN_RATIO = 0.9
TRAIN_PERIOD: Tuple[Optional[str], Optional[str]] = (None, None)
TEST_PERIOD: Tuple[Optional[str], Optional[str]] = (None, None)

# Quick test mode: Set to a small number (e.g. 100) to use only first N timesteps for fast testing
# Set to None to use the full dataset
MAX_TIMESTEPS: Optional[int] = 200  # Use only 200 timesteps for quick testing

EXTRA_EVAL_PERIODS: List[Tuple[Optional[str], Optional[str]]] = [
    # Example: ("2022-07-01 00:00:00", "2022-07-15 00:00:00"),
]

ENCODER_HIDDEN = [64, 128, 128]
LATENT_GRID = (500, 500)
K_NEIGHBORS = 4

EPOCHS = 1  # Set to 1 for quick testing, increase for full training (20+ recommended)
BATCH_SIZE = 4
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 5e-5
DROPOUT = 0.15

HEATMAP_GRID = (500, 500)


# --------------------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------------------


def print_model_info(model: nn.Module, model_name: str = "Model") -> None:
    """Print model architecture summary and parameter count."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_size_mb = total_params * 4 / (1024 ** 2)  # Assuming float32

    print(f"\n{'=' * 70}")
    print(f"{model_name} Architecture Summary")
    print(f"{'=' * 70}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size (float32): {param_size_mb:.2f} MB")
    print(f"\nLayer-wise Parameter Count:")
    print(f"{'-' * 70}")
    for name, param in model.named_parameters():
        print(f"  {name:50s} {param.numel():>15,} params  {tuple(param.shape)}")
    print(f"{'=' * 70}\n")


# --------------------------------------------------------------------------------------
# Model definition
# --------------------------------------------------------------------------------------


class TemporalGCNPredictor(nn.Module):
    """Predict next-timestep PM2.5 using stacked GCN layers and latent grid."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Sequence[int],
        latent_grid: Tuple[int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.latent_grid = latent_grid

        encoder_layers: List[GCNConv] = []
        prev = in_channels
        for hidden in hidden_channels:
            encoder_layers.append(GCNConv(prev, hidden))
            prev = hidden
        self.encoder = nn.ModuleList(encoder_layers)

        self.latent_row = nn.Linear(prev, latent_grid[0])
        self.latent_col = nn.Linear(prev, latent_grid[1])

        self.output_head = GCNConv(prev, 1)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.encoder:
            layer.reset_parameters()
        self.output_head.reset_parameters()
        nn.init.xavier_uniform_(self.latent_row.weight)
        nn.init.xavier_uniform_(self.latent_col.weight)
        nn.init.zeros_(self.latent_row.bias)
        nn.init.zeros_(self.latent_col.bias)

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        x, edge_index = data.x, data.edge_index
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        h = x
        for conv in self.encoder:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = self.dropout(h)

        pooled = global_mean_pool(h, batch)
        latent_row = self.latent_row(pooled)
        latent_col = self.latent_col(pooled)
        latent_map = torch.einsum("bi,bj->bij", latent_row, latent_col)

        pm25_pred = self.output_head(h, edge_index)
        return pm25_pred, latent_map


# --------------------------------------------------------------------------------------
# Training / evaluation routines
# --------------------------------------------------------------------------------------


def train_epoch(
    model: TemporalGCNPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    progress = tqdm(loader, desc="Training", unit="batch", leave=False)
    for batch in progress:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred, _ = model(batch)
        loss = F.mse_loss(pred.squeeze(-1), batch.y.squeeze(-1))
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(
    model: TemporalGCNPredictor,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    total_sq_error = 0.0
    total_abs_error = 0.0
    total_count = 0

    latest_latent = None
    latest_target = None
    latest_pred = None
    latest_positions = None

    for batch in loader:
        batch = batch.to(device)
        pred, latent_map = model(batch)
        pred_vals = pred.squeeze(-1)
        target_vals = batch.y.squeeze(-1)

        total_sq_error += torch.sum((pred_vals - target_vals) ** 2).item()
        total_abs_error += torch.sum(torch.abs(pred_vals - target_vals)).item()
        total_count += target_vals.numel()

        latest_latent = latent_map.detach().cpu()
        latest_target = target_vals.detach().cpu().unsqueeze(-1)
        latest_pred = pred_vals.detach().cpu().unsqueeze(-1)
        latest_positions = batch.pos.detach().cpu()

    rmse = math.sqrt(total_sq_error / max(total_count, 1))
    mae = total_abs_error / max(total_count, 1)
    if latest_latent is None:
        raise RuntimeError("Evaluation produced no results.")
    return rmse, mae, latest_latent, latest_target, latest_pred, latest_positions


# --------------------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------------------


def plot_prediction_triptych(
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    target_pm25: torch.Tensor,
    latent_map: torch.Tensor,
    predicted_pm25: torch.Tensor,
    out_path: Path,
    grid_shape: Tuple[int, int],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pos_np = positions.cpu().numpy()
    target_np = target_pm25.squeeze(-1).cpu().numpy()
    predicted_np = predicted_pm25.squeeze(-1).cpu().numpy()
    latent_np = latent_map.squeeze(0).cpu().numpy()

    target_grid, extent = inverse_distance_heatmap(pos_np, target_np, grid_shape)
    predicted_grid, _ = inverse_distance_heatmap(pos_np, predicted_np, grid_shape)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    im0 = axes[0].imshow(target_grid, origin="lower", extent=extent, cmap="magma")
    axes[0].scatter(pos_np[:, 1], pos_np[:, 0], c=target_np, cmap="magma", edgecolors="white", s=50)
    draw_graph_overlay(axes[0], pos_np, edge_index, color="white")
    axes[0].set_title("Ground Truth PM2.5 (t+1)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(latent_np, origin="lower", cmap="viridis")
    axes[1].set_title("Latent Representation (500x500)")
    axes[1].set_xlabel("Latent Dimension")
    axes[1].set_ylabel("Latent Dimension")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(predicted_grid, origin="lower", extent=extent, cmap="magma")
    axes[2].scatter(pos_np[:, 1], pos_np[:, 0], c=predicted_np, cmap="magma", edgecolors="white", s=50)
    draw_graph_overlay(axes[2], pos_np, edge_index, color="white")
    axes[2].set_title("Predicted PM2.5 (t+1)")
    axes[2].set_xlabel("Longitude")
    axes[2].set_ylabel("Latitude")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for axis in axes:
        axis.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not ANCONA_CSV.exists() or not ATHENS_CSV.exists():
        raise FileNotFoundError("Ancona or Athens dataset missing. Verify CSV paths.")

    athens_count = count_csv_rows(ATHENS_CSV)
    ancona_df = load_ancona_dataframe(ANCONA_CSV)

    print(f"Ancona dataset records: {len(ancona_df):,}, shape: {ancona_df.shape}")
    print(f"Athens dataset records: {athens_count:,}")
    print(f"Record count difference (Ancona - Athens): {len(ancona_df) - athens_count:,}")

    feature_columns = infer_feature_columns(ancona_df, exclude=["station_id", "time_idx"])
    if PM25_COLUMN not in feature_columns:
        feature_columns.append(PM25_COLUMN)

    # Apply timestep limit for quick testing if MAX_TIMESTEPS is set
    if MAX_TIMESTEPS is not None:
        unique_times = sorted(ancona_df["time_idx"].unique())
        if len(unique_times) > MAX_TIMESTEPS:
            selected_times = unique_times[:MAX_TIMESTEPS]
            ancona_df = ancona_df[ancona_df["time_idx"].isin(selected_times)].copy()
            print(f"Quick test mode: Using only first {MAX_TIMESTEPS} timesteps out of {len(unique_times)}")

    ancona_df = fill_stationwise_missing(ancona_df, feature_columns)

    coords = station_coordinates(ancona_df)
    edge_index = build_knn_edge_index(coords, k=K_NEIGHBORS)
    print(f"Discovered {coords.shape[0]} monitoring stations and {len(feature_columns)} feature columns.")

    split = split_time_indices(
        ancona_df,
        train_ratio=TRAIN_RATIO,
        train_period=TRAIN_PERIOD,
        test_period=TEST_PERIOD,
    )
    print(f"Training timesteps: {len(split.train)}, testing timesteps: {len(split.test)}")

    train_df = ancona_df[ancona_df["time_idx"].isin(split.train)]
    scaler = FeatureScaler.from_dataframe(train_df, feature_columns)

    all_pairs = build_prediction_pairs(
        ancona_df,
        feature_columns,
        PM25_COLUMN,
        edge_index,
        scaler,
        coords,
    )
    train_pairs = filter_graphs_by_indices(all_pairs, split.train)
    test_pairs = filter_graphs_by_indices(all_pairs, split.test)

    train_loader = DataLoader(train_pairs, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_pairs, batch_size=1, shuffle=False)

    model = TemporalGCNPredictor(
        in_channels=len(feature_columns),
        hidden_channels=ENCODER_HIDDEN,
        latent_grid=LATENT_GRID,
        dropout=DROPOUT,
    ).to(device)

    # Print model information
    print_model_info(model, "Temporal GCN Predictor")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    print("Starting temporal prediction training...")
    for epoch in range(1, EPOCHS + 1):
        avg_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Epoch {epoch:02d}/{EPOCHS} - training MSE loss: {avg_loss:.5f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved temporal predictor weights to {MODEL_PATH}")

    rmse, mae, latent_map, target_pm25, predicted_pm25, positions = evaluate(model, test_loader, device)
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAE:  {mae:.4f}")

    plot_prediction_triptych(
        positions,
        edge_index,
        target_pm25,
        latent_map,
        predicted_pm25,
        PLOT_PATH,
        HEATMAP_GRID,
    )
    print(f"Wrote temporal prediction visualization to {PLOT_PATH}")

    for period in EXTRA_EVAL_PERIODS:
        start, end = period
        period_graphs = select_period_graphs(all_pairs, ancona_df, start, end)
        if not period_graphs:
            print(f"Skipping extra evaluation window ({start}, {end}) - no matching timesteps.")
            continue
        loader = DataLoader(period_graphs, batch_size=1, shuffle=False)
        rmse_p, mae_p, *_ = evaluate(model, loader, device)
        print(f"Extra period ({start}, {end}) -> RMSE: {rmse_p:.4f}, MAE: {mae_p:.4f}")


if __name__ == "__main__":
    main()
