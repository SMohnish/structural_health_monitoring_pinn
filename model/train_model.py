import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_feature_table():
    meta = pd.read_csv("data/dataset_samples.csv")
    sensors = pd.read_csv("data/dataset_sensors.csv")

    # Pivot the 8 noisy sensor readings per beam into columns: w_0 ... w_7
    sensors_sorted = sensors.sort_values(["id", "x_rel"]).copy()
    sensors_sorted["s_idx"] = sensors_sorted.groupby("id").cumcount()
    w_pivot = sensors_sorted.pivot(index="id", columns="s_idx", values="w_noisy")
    w_pivot.columns = [f"w_{i}" for i in w_pivot.columns]

    df = meta.merge(w_pivot, on="id").reset_index(drop=True)

    # Handle healthy beams cleanly (if depth column doesn't exist yet, assume all cracked)
    if "depth" in df.columns:
        df["is_cracked"] = (df["depth"] > 0).astype(np.float32)
    else:
        df["depth"] = 0.30
        df["is_cracked"] = 1.0

    if "sigma" not in df.columns:
        df["sigma"] = 0.03

    sensor_cols = [c for c in df.columns if c.startswith("w_")]
    feature_cols = ["L", "q", "EI0"] + sensor_cols
    return df, feature_cols


class BeamDataset(Dataset):
    def __init__(self, X, is_cracked, targets):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.is_cracked = torch.tensor(is_cracked, dtype=torch.float32).unsqueeze(1)
        self.targets = torch.tensor(targets, dtype=torch.float32)  # [xc, depth, sigma]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.is_cracked[idx], self.targets[idx]


class GeneralisedBeamNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        # Head 1: Binary classification (healthy vs cracked)
        self.cls_head = nn.Linear(64, 1)
        # Head 2: Crack parameters [xc, depth, sigma]
        self.reg_head = nn.Linear(64, 3)

    def forward(self, x):
        h = self.backbone(x)
        logit = self.cls_head(h)
        raw_reg = self.reg_head(h)
        # Bound outputs physically: xc in [0,1], depth in [0,1], sigma in [0.005, 0.15]
        xc = torch.sigmoid(raw_reg[:, 0:1])
        depth = torch.sigmoid(raw_reg[:, 1:2])
        sigma = 0.005 + 0.145 * torch.sigmoid(raw_reg[:, 2:3])
        return logit, torch.cat([xc, depth, sigma], dim=1)


def main():
    out_dir = "outputs_generalised"
    os.makedirs(out_dir, exist_ok=True)

    df, feature_cols = build_feature_table()
    has_both_classes = df["is_cracked"].nunique() > 1
    stratify_col = df["is_cracked"] if has_both_classes else None

    # 1. Shuffled 70 / 15 / 15 Train / Val / Test Split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, shuffle=True, stratify=stratify_col
    )
    stratify_temp = temp_df["is_cracked"] if has_both_classes else None
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, shuffle=True, stratify=stratify_temp
    )

    print(f"Dataset split | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Cracked ratio | Train: {train_df['is_cracked'].mean():.2%} | Has healthy beams: {has_both_classes}")

    # 2. Fit StandardScaler ONLY on training features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_val = scaler.transform(val_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)

    target_cols = ["x_crack_rel", "depth", "sigma"]
    train_ds = BeamDataset(X_train, train_df["is_cracked"].values, train_df[target_cols].values)
    val_ds = BeamDataset(X_val, val_df["is_cracked"].values, val_df[target_cols].values)
    test_ds = BeamDataset(X_test, test_df["is_cracked"].values, test_df[target_cols].values)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = GeneralisedBeamNet(in_dim=len(feature_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=15)

    bce_loss = nn.BCEWithLogitsLoss()
    reg_loss = nn.SmoothL1Loss(reduction="none")

    epochs = 200
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_sum = 0.0
        for xb, yb_cls, yb_reg in train_loader:
            xb, yb_cls, yb_reg = xb.to(device), yb_cls.to(device), yb_reg.to(device)
            optimizer.zero_grad()

            logits, preds = model(xb)
            l_cls = bce_loss(logits, yb_cls)

            # Mask regression loss so healthy beams (yb_cls == 0) don't corrupt xc/depth/sigma
            mask = yb_cls
            per_sample_reg = reg_loss(preds, yb_reg).mean(dim=1, keepdim=True)
            l_reg = (per_sample_reg * mask).sum() / (mask.sum() + 1e-6)

            loss = l_cls + 10.0 * l_reg
            loss.backward()
            optimizer.step()
            tr_sum += loss.item() * len(xb)

        train_loss = tr_sum / len(train_ds)

        # Validation
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for xb, yb_cls, yb_reg in val_loader:
                xb, yb_cls, yb_reg = xb.to(device), yb_cls.to(device), yb_reg.to(device)
                logits, preds = model(xb)
                l_cls = bce_loss(logits, yb_cls)
                mask = yb_cls
                per_sample_reg = reg_loss(preds, yb_reg).mean(dim=1, keepdim=True)
                l_reg = (per_sample_reg * mask).sum() / (mask.sum() + 1e-6)
                val_sum += (l_cls + 10.0 * l_reg).item() * len(xb)

        val_loss = val_sum / len(val_ds)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(out_dir, "best_generalised_net.pt"))

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | train_loss={train_loss:.4e} | val_loss={val_loss:.4e}")

    # 3. Evaluate on Unseen Test Set
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_generalised_net.pt"), map_location=device))
    model.eval()
    all_probs, all_cls, all_preds, all_true = [], [], [], []
    with torch.no_grad():
        for xb, yb_cls, yb_reg in test_loader:
            logits, preds = model(xb.to(device))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_cls.append(yb_cls.numpy())
            all_preds.append(preds.cpu().numpy())
            all_true.append(yb_reg.numpy())

    probs = np.vstack(all_probs).flatten()
    y_cls = np.vstack(all_cls).flatten()
    preds = np.vstack(all_preds)
    trues = np.vstack(all_true)

    cracked_idx = y_cls == 1.0
    xc_mae = np.mean(np.abs(preds[cracked_idx, 0] - trues[cracked_idx, 0])) * 100
    print("\n=== Unseen Test Set Summary ===")
    print(f"Detection Accuracy : {((probs >= 0.5) == y_cls).mean() * 100:.2f}%")
    print(f"Crack Loc MAE (x/L): {xc_mae:.2f}% of beam length")

    # Separate Plots
    plt.figure(figsize=(8, 5), dpi=180)
    plt.semilogy(history["train_loss"], label="Train Loss")
    plt.semilogy(history["val_loss"], label="Val Loss")
    plt.title("Generalised Multi-Task Model Loss History")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Log Scale)")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "generalised_loss_history.png"), dpi=180)

    plt.figure(figsize=(6, 6), dpi=180)
    plt.scatter(trues[cracked_idx, 0], preds[cracked_idx, 0], alpha=0.6, edgecolors="k")
    plt.plot([0, 1], [0, 1], "r--", label="Perfect Prediction")
    plt.title(f"Test Set Crack Localization (MAE: {xc_mae:.2f}% of L)")
    plt.xlabel("True Crack Location (x / L)")
    plt.ylabel("Predicted Crack Location (x / L)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_xc_parity.png"), dpi=180)
    plt.show()


if __name__ == "__main__":
    main()