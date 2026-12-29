import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BeamDataset(Dataset):
    def __init__(self, X, is_cracked, targets):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.is_cracked = torch.tensor(is_cracked, dtype=torch.float32).unsqueeze(1)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.is_cracked[idx], self.targets[idx]


class GeneralisedBeamNet(nn.Module):
    def __init__(self, in_dim, dropout=0.15):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.cls_head = nn.Linear(64, 1)
        self.reg_head = nn.Linear(64, 3)

    def forward(self, x):
        h = self.backbone(x)
        logit = self.cls_head(h)
        raw_reg = self.reg_head(h)
        xc = torch.sigmoid(raw_reg[:, 0:1])
        depth = torch.sigmoid(raw_reg[:, 1:2])
        sigma = 0.005 + 0.145 * torch.sigmoid(raw_reg[:, 2:3])
        return logit, torch.cat([xc, depth, sigma], dim=1)


def main():
    processed_dir = "data/processed"
    out_dir = "outputs_generalised"
    os.makedirs(out_dir, exist_ok=True)

    # load train, validation, and test splits
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    with open(os.path.join(processed_dir, "feature_cols.json"), "r") as f:
        feature_cols = json.load(f)["scaled"]

    target_cols = ["x_crack_rel", "depth", "sigma"]

    train_ds = BeamDataset(train_df[feature_cols].values, train_df["is_cracked"].values, train_df[target_cols].values)
    val_ds = BeamDataset(val_df[feature_cols].values, val_df["is_cracked"].values, val_df[target_cols].values)
    test_ds = BeamDataset(test_df[feature_cols].values, test_df["is_cracked"].values, test_df[target_cols].values)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    print(f"Loaded splits | Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)} | Device: {device}")

    # model, optimizer, scheduler, and losses
    model = GeneralisedBeamNet(in_dim=len(feature_cols), dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    max_epochs = 500
    patience = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    bce_loss = nn.BCEWithLogitsLoss()
    reg_loss = nn.SmoothL1Loss(reduction="none")

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_sum = 0.0
        for xb, yb_cls, yb_reg in train_loader:
            xb, yb_cls, yb_reg = xb.to(device), yb_cls.to(device), yb_reg.to(device)
            optimizer.zero_grad()

            logits, preds = model(xb)
            l_cls = bce_loss(logits, yb_cls)
            # mask regression loss so only cracked samples contribute
            mask = yb_cls
            per_sample_reg = reg_loss(preds, yb_reg).mean(dim=1, keepdim=True)
            l_reg = (per_sample_reg * mask).sum() / (mask.sum() + 1e-6)

            loss = l_cls + 15.0 * l_reg
            loss.backward()
            optimizer.step()
            tr_sum += loss.item() * len(xb)

        scheduler.step()
        train_loss = tr_sum / len(train_ds)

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
                val_sum += (l_cls + 15.0 * l_reg).item() * len(xb)

        val_loss = val_sum / len(val_ds)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_generalised_net.pt"))
        else:
            epochs_no_improve += 1

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | train_loss={train_loss:.4e} | val_loss={val_loss:.4e} | best={best_val_loss:.4e}")

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
            break

    # evaluate best checkpoint on test set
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
    y_hat = (probs >= 0.5).astype(np.float32)
    preds = np.vstack(all_preds)
    trues = np.vstack(all_true)

    acc = (y_hat == y_cls).mean() * 100
    prec = precision_score(y_cls, y_hat, zero_division=0) * 100
    rec = recall_score(y_cls, y_hat, zero_division=0) * 100
    f1 = f1_score(y_cls, y_hat, zero_division=0) * 100
    cm = confusion_matrix(y_cls, y_hat)

    cracked_idx = y_cls == 1.0
    xc_mae = np.mean(np.abs(preds[cracked_idx, 0] - trues[cracked_idx, 0])) * 100
    depth_mae = np.mean(np.abs(preds[cracked_idx, 1] - trues[cracked_idx, 1])) * 100
    sigma_mae = np.mean(np.abs(preds[cracked_idx, 2] - trues[cracked_idx, 2])) * 100

    print("\n=== Unseen Test Set Summary ===")
    print(f"Detection Accuracy : {acc:.2f}%")
    print(f"Precision          : {prec:.2f}%")
    print(f"Recall             : {rec:.2f}%")
    print(f"F1 Score           : {f1:.2f}%")
    print(f"Confusion Matrix   : TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
    print(f"Crack Loc MAE (x/L): {xc_mae:.2f}% of beam length")
    print(f"Crack Depth MAE    : {depth_mae:.2f}%")
    print(f"Crack Width MAE    : {sigma_mae:.2f}% of beam length")

    # save loss curve and parity plots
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
    plt.scatter(trues[cracked_idx, 0], preds[cracked_idx, 0], alpha=0.65, edgecolors="k")
    plt.plot([0, 1], [0, 1], "r--", label="Perfect Prediction")
    plt.title(f"Test Set Crack Localization (MAE: {xc_mae:.2f}% of L)")
    plt.xlabel("True Crack Location (x / L)")
    plt.ylabel("Predicted Crack Location (x / L)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_xc_parity.png"), dpi=180)

    plt.figure(figsize=(6, 6), dpi=180)
    plt.scatter(trues[cracked_idx, 1], preds[cracked_idx, 1], alpha=0.65, color="tab:orange", edgecolors="k")
    plt.plot([0, 0.8], [0, 0.8], "r--", label="Perfect Prediction")
    plt.title(f"Test Set Crack Depth Prediction (MAE: {depth_mae:.2f}%)")
    plt.xlabel("True Crack Depth (d)")
    plt.ylabel("Predicted Crack Depth (d)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_depth_parity.png"), dpi=180)

    plt.figure(figsize=(6, 6), dpi=180)
    plt.scatter(trues[cracked_idx, 2], preds[cracked_idx, 2], alpha=0.65, color="tab:green", edgecolors="k")
    plt.plot([0.01, 0.08], [0.01, 0.08], "r--", label="Perfect Prediction")
    plt.title(f"Test Set Crack Width Prediction (MAE: {sigma_mae:.2f}% of L)")
    plt.xlabel("True Crack Width (sigma)")
    plt.ylabel("Predicted Crack Width (sigma)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_sigma_parity.png"), dpi=180)

    print(f"\nSaved 4 separate plots and checkpoint to {out_dir}/")
    plt.show()


if __name__ == "__main__":
    main()