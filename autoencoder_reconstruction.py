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
    # Enable running as a module or standalone script
    from .pipeline_utils import (
        FeatureScaler,
        build_knn_edge_index,
        build_reconstruction_graphs,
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
except ImportError:  # pragma: no cover - fallback when executed directly
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from pipeline_utils import (  # type: ignore
        FeatureScaler,
        build_knn_edge_index,
        build_reconstruction_graphs,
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
MODEL_PATH = OUTPUT_DIR / "reconstruction_autoencoder"
PLOT_PATH = OUTPUT_DIR / "reconstruction_triptych.png"

PM25_COLUMN = "PM2.5"

# Train/test split: defaults to 90/10 ratio but supports explicit periods via variables below
TRAIN_RATIO = 0.9
# Set to ("2021-09-01 00:00:00", "2022-06-01 00:00:00") etc. to override ratio
TRAIN_PERIOD: Tuple[Optional[str], Optional[str]] = (None, None)
# Set to align with a specific evaluation window if desired
TEST_PERIOD: Tuple[Optional[str], Optional[str]] = (None, None)

# SET LESS TIMESTEPS HERE FOR TESTING, OR SET TO 'None' FOR FULL DATASET 
MAX_TIMESTEPS: Optional[int] = 200  # Use only 200 timesteps for quick testing

# Additional evaluation windows beyond the default test split
EXTRA_EVAL_PERIODS: List[Tuple[Optional[str], Optional[str]]] = [
    # Example: ("2022-08-01 00:00:00", "2022-08-31 23:00:00"),
]

# Model / training hyperparameters
ENCODER_HIDDEN = [64, 128]
DECODER_HIDDEN = 96
LATENT_GRID = (50,50) #(500, 500)
K_NEIGHBORS = 4

EPOCHS = 10  #
BATCH_SIZE = 1  # 
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
DROPOUT = 0.1

# Visualization grid resolution for spatial heatmaps (matches latent size requirement)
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


class LatentGCNAutoencoder(nn.Module):
    """GCN autoencoder that compresses into a 500x500 latent grid."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Sequence[int],
        num_nodes: int,
        latent_grid: Tuple[int, int] = (500, 500),
        decoder_hidden: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_nodes = num_nodes
        self.latent_grid = latent_grid
        self.decoder_hidden = decoder_hidden

        encoder_layers: List[GCNConv] = []
        prev = in_channels
        for hidden in hidden_channels:
            encoder_layers.append(GCNConv(prev, hidden))
            prev = hidden
        self.encoder = nn.ModuleList(encoder_layers)

        self.latent_row = nn.Linear(prev, latent_grid[0])
        self.latent_col = nn.Linear(prev, latent_grid[1])

        self.latent_to_nodes = nn.Linear(latent_grid[0] * latent_grid[1], num_nodes * decoder_hidden)

        self.decoder = nn.ModuleList(
            [
                GCNConv(decoder_hidden, decoder_hidden),
                GCNConv(decoder_hidden, in_channels),
            ]
        )

        self.dropout = nn.Dropout(dropout)

        # Initialize weights for stability
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.encoder:
            layer.reset_parameters()
        for layer in self.decoder:
            layer.reset_parameters()
        nn.init.xavier_uniform_(self.latent_row.weight)
        nn.init.xavier_uniform_(self.latent_col.weight)
        nn.init.xavier_uniform_(self.latent_to_nodes.weight)
        nn.init.zeros_(self.latent_row.bias)
        nn.init.zeros_(self.latent_col.bias)
        nn.init.zeros_(self.latent_to_nodes.bias)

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

        row_latent = self.latent_row(pooled)
        col_latent = self.latent_col(pooled)
        latent_map = torch.einsum("bi,bj->bij", row_latent, col_latent)

        latent_vec = latent_map.view(latent_map.size(0), -1)
        node_latent = self.latent_to_nodes(latent_vec)
        node_latent = node_latent.view(latent_map.size(0), self.num_nodes, self.decoder_hidden)

        # Align decoder node embeddings with batched node order
        decoded_features = torch.zeros(
            (batch.size(0), self.decoder_hidden), device=node_latent.device, dtype=node_latent.dtype
        )
        batch_cpu = batch.detach().cpu()
        counts = torch.bincount(batch_cpu, minlength=int(batch_cpu.max().item()) + 1)
        for graph_idx in range(node_latent.size(0)):
            node_count = int(counts[graph_idx].item()) if graph_idx < counts.size(0) else self.num_nodes
            mask = batch == graph_idx
            decoded_features[mask] = node_latent[graph_idx, :node_count]

        h = decoded_features
        for idx, conv in enumerate(self.decoder):
            h = conv(h, edge_index)
            if idx < len(self.decoder) - 1:
                h = F.relu(h)

        return h, latent_map


# --------------------------------------------------------------------------------------
# Visualization helper
# --------------------------------------------------------------------------------------


def plot_reconstruction_triptych(
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    original_pm25: torch.Tensor,
    latent_map: torch.Tensor,
    reconstructed_pm25: torch.Tensor,
    out_path: Path,
    grid_shape: Tuple[int, int],
) -> None:
    """Create side-by-side visualization of original, latent, and reconstructed views."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pos_np = positions.cpu().numpy()
    orig_np = original_pm25.squeeze(-1).cpu().numpy()
    recon_np = reconstructed_pm25.squeeze(-1).cpu().numpy()
    latent_np = latent_map.squeeze(0).cpu().numpy()

    original_grid, extent = inverse_distance_heatmap(pos_np, orig_np, grid_shape)
    reconstructed_grid, _ = inverse_distance_heatmap(pos_np, recon_np, grid_shape)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    im0 = axes[0].imshow(original_grid, origin="lower", extent=extent, cmap="inferno")
    axes[0].scatter(pos_np[:, 1], pos_np[:, 0], c=orig_np, cmap="inferno", edgecolors="white", s=50)
    draw_graph_overlay(axes[0], pos_np, edge_index, color="white")
    axes[0].set_title("Original PM2.5 Spatial Graph")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(latent_np, origin="lower", cmap="viridis")
    axes[1].set_title("500x500 Latent Representation")
    axes[1].set_xlabel("Latent Dimension")
    axes[1].set_ylabel("Latent Dimension")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(reconstructed_grid, origin="lower", extent=extent, cmap="inferno")
    axes[2].scatter(pos_np[:, 1], pos_np[:, 0], c=recon_np, cmap="inferno", edgecolors="white", s=50)
    draw_graph_overlay(axes[2], pos_np, edge_index, color="white")
    axes[2].set_title("Reconstructed PM2.5 Spatial Graph")
    axes[2].set_xlabel("Longitude")
    axes[2].set_ylabel("Latitude")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for axis in axes:
        axis.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Training / evaluation routines
# --------------------------------------------------------------------------------------


def train_epoch(
    model: LatentGCNAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    epoch_loss = 0.0

    progress = tqdm(loader, desc="Training", unit="batch", leave=False)
    for batch in progress:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        recon, _ = model(batch)
        loss = F.mse_loss(recon, batch.x)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = epoch_loss / max(len(loader), 1)
    return avg_loss


@torch.no_grad()
def evaluate_reconstruction(
    model: LatentGCNAutoencoder,
    loader: DataLoader,
    scaler: FeatureScaler,
    device: torch.device,
    feature_columns: Sequence[str],
    pm25_column: str,
) -> Tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    pm25_index = feature_columns.index(pm25_column)
    total_sq_error = 0.0
    total_abs_error = 0.0
    total_count = 0

    latest_latent = None
    latest_true_pm25 = None
    latest_recon_pm25 = None
    latest_positions = None

    for batch in loader:
        batch = batch.to(device)
        recon, latent_map = model(batch)
        recon_denorm = scaler.inverse_transform(recon)
        target_denorm = scaler.inverse_transform(batch.x)

        pm25_pred = recon_denorm[:, pm25_index]
        pm25_true = target_denorm[:, pm25_index]

        total_sq_error += torch.sum((pm25_pred - pm25_true) ** 2).item()
        total_abs_error += torch.sum(torch.abs(pm25_pred - pm25_true)).item()
        total_count += pm25_true.numel()

        latest_latent = latent_map.detach().cpu()
        latest_true_pm25 = pm25_true.detach().cpu().unsqueeze(-1)
        latest_recon_pm25 = pm25_pred.detach().cpu().unsqueeze(-1)
        latest_positions = batch.pos.detach().cpu()

    rmse = math.sqrt(total_sq_error / max(total_count, 1))
    mae = total_abs_error / max(total_count, 1)
    if latest_latent is None:
        raise RuntimeError("Evaluation loader produced no batches.")
    return rmse, mae, latest_latent, latest_true_pm25, latest_recon_pm25, latest_positions


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not ANCONA_CSV.exists():
        raise FileNotFoundError(f"Expected dataset at {ANCONA_CSV.resolve()}")
    if not ATHENS_CSV.exists():
        raise FileNotFoundError(f"Expected dataset at {ATHENS_CSV.resolve()}")

    athens_count = count_csv_rows(ATHENS_CSV)
    ancona_df = load_ancona_dataframe(ANCONA_CSV)

    print(f"Ancona dataset records: {len(ancona_df):,}, shape: {ancona_df.shape}")
    print(f"Athens dataset records: {athens_count:,}")
    print(f"Record count difference (Ancona - Athens): {len(ancona_df) - athens_count:,}")

    feature_columns = infer_feature_columns(ancona_df, exclude=["time_idx", "station_id"])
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
    num_nodes = coords.shape[0]
    print(f"Discovered {num_nodes} monitoring stations and {len(feature_columns)} feature columns.")

    split = split_time_indices(
        ancona_df,
        train_ratio=TRAIN_RATIO,
        train_period=TRAIN_PERIOD,
        test_period=TEST_PERIOD,
    )
    print(f"Training timesteps: {len(split.train)}, testing timesteps: {len(split.test)}")

    train_df = ancona_df[ancona_df["time_idx"].isin(split.train)].copy()
    scaler = FeatureScaler.from_dataframe(train_df, feature_columns)

    all_graphs = build_reconstruction_graphs(
        ancona_df,
        feature_columns,
        PM25_COLUMN,
        edge_index,
        scaler,
        coords,
    )

    train_graphs = filter_graphs_by_indices(all_graphs, split.train)
    test_graphs = filter_graphs_by_indices(all_graphs, split.test)

    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)

    model = LatentGCNAutoencoder(
        in_channels=len(feature_columns),
        hidden_channels=ENCODER_HIDDEN,
        num_nodes=num_nodes,
        latent_grid=LATENT_GRID,
        decoder_hidden=DECODER_HIDDEN,
        dropout=DROPOUT,
    ).to(device)

    # Print model information
    print_model_info(model, "GCN Autoencoder")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler_gpu = scaler.to(device)

    loss = []

    print("Starting autoencoder training...")
    for epoch in range(1, EPOCHS + 1):
        avg_loss = train_epoch(model, train_loader, optimizer, device)
        torch.save(model.state_dict(), f"{MODEL_PATH}_{epoch}.pt")
        loss.append(avg_loss)
        print(f"Epoch {epoch:02d}/{EPOCHS} - training MSE loss: {avg_loss:.5f}")


    #torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved trained autoencoder weights to {MODEL_PATH}")

    #Print out loss 
    plt.plot(range(1,EPOCHS+1),loss)

    rmse, mae, latent_map, true_pm25, recon_pm25, positions = evaluate_reconstruction(
        model, test_loader, scaler_gpu, device, feature_columns, PM25_COLUMN
    )
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAE:  {mae:.4f}")

    plot_reconstruction_triptych(
        positions,
        edge_index,
        true_pm25,
        latent_map,
        recon_pm25,
        PLOT_PATH,
        HEATMAP_GRID,
    )
    print(f"Wrote reconstruction triptych to {PLOT_PATH}")

    # Optional extra evaluations on configurable periods
    for period in EXTRA_EVAL_PERIODS:
        start, end = period
        period_graphs = select_period_graphs(all_graphs, ancona_df, start, end)
        if not period_graphs:
            print(f"Skipping extra evaluation window ({start}, {end}) - no matching timesteps.")
            continue
        loader = DataLoader(period_graphs, batch_size=BATCH_SIZE, shuffle=False)
        rmse_p, mae_p, *_ = evaluate_reconstruction(
            model, loader, scaler_gpu, device, feature_columns, PM25_COLUMN
        )
        print(f"Extra period ({start}, {end}) -> RMSE: {rmse_p:.4f}, MAE: {mae_p:.4f}")


if __name__ == "__main__":
    main()
