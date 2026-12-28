import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def export_pointcloud_vtk(coords, scalars_dict, out_path, title="Beam SHM Point Cloud"):
    """Export 3D coordinates (N, 3) as a legacy ASCII VTK POLYDATA point cloud."""
    n_pts = len(coords)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{title}\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n")

        for x, y, z in coords:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

        f.write(f"\nVERTICES {n_pts} {n_pts * 2}\n")
        for i in range(n_pts):
            f.write(f"1 {i}\n")

        f.write(f"\nPOINT_DATA {n_pts}\n")
        for name, (values, dtype) in scalars_dict.items():
            f.write(f"SCALARS {name} {dtype} 1\n")
            f.write("LOOKUP_TABLE default\n")
            for v in values:
                f.write(f"{v}\n")

    print(f"  Saved {out_path} ({n_pts} points)")


def export_error_lines_vtk(true_coords, pred_coords, scalars_dict, out_path, title="True vs Predicted Crack Vectors"):
    """
    Export line segments connecting each true crack (2*i) to its predicted crack (2*i + 1).
    Point scalar `is_pred` = 0 for True, 1 for Predicted.
    """
    n_pairs = len(true_coords)
    n_pts = n_pairs * 2
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{title}\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n")

        for i in range(n_pairs):
            tx, ty, tz = true_coords[i]
            px, py, pz = pred_coords[i]
            f.write(f"{tx:.6f} {ty:.6f} {tz:.6f}\n")
            f.write(f"{px:.6f} {py:.6f} {pz:.6f}\n")

        f.write(f"\nLINES {n_pairs} {n_pairs * 3}\n")
        for i in range(n_pairs):
            f.write(f"2 {2 * i} {2 * i + 1}\n")

        f.write(f"\nPOINT_DATA {n_pts}\n")
        f.write("SCALARS is_pred float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for _ in range(n_pairs):
            f.write("0.0\n")
            f.write("1.0\n")

        for name, (values, dtype) in scalars_dict.items():
            f.write(f"SCALARS {name} {dtype} 1\n")
            f.write("LOOKUP_TABLE default\n")
            for v in values:
                f.write(f"{v}\n")
                f.write(f"{v}\n")

    print(f"  Saved {out_path} ({n_pairs} error vectors)")


def main():
    processed_dir = "data/processed"
    out_dir = "outputs_generalised"
    vtk_dir = os.path.join(out_dir, "vtk")
    os.makedirs(vtk_dir, exist_ok=True)

    # 1. Load test set and feature columns
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))
    with open(os.path.join(processed_dir, "feature_cols.json"), "r") as f:
        feature_cols = json.load(f)["scaled"]

    X_test = torch.tensor(test_df[feature_cols].values, dtype=torch.float32, device=device)

    # 2. Load trained model checkpoint
    model = GeneralisedBeamNet(in_dim=len(feature_cols), dropout=0.15).to(device)
    model_path = os.path.join(out_dir, "best_generalised_net.pt")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Run inference
    with torch.no_grad():
        logits, preds = model(X_test)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        preds_np = preds.cpu().numpy()

    pred_is_cracked = (probs >= 0.5).astype(int)

    # Zero out predicted crack parameters for beams predicted as healthy
    xc_pred = np.where(pred_is_cracked == 1, preds_np[:, 0], 0.0)
    depth_pred = np.where(pred_is_cracked == 1, preds_np[:, 1], 0.0)
    sigma_pred = np.where(pred_is_cracked == 1, preds_np[:, 2], 0.0)

    # 4. Save predictions CSV
    results_df = pd.DataFrame({
        "id": test_df["id"].values,
        "true_is_cracked": test_df["is_cracked"].astype(int).values,
        "pred_is_cracked": pred_is_cracked,
        "pred_prob": probs,
        "true_xc": test_df["x_crack_rel"].values,
        "pred_xc": xc_pred,
        "true_depth": test_df["depth"].values,
        "pred_depth": depth_pred,
        "true_sigma": test_df["sigma"].values,
        "pred_sigma": sigma_pred,
        "xc_abs_err": np.abs(xc_pred - test_df["x_crack_rel"].values),
        "depth_abs_err": np.abs(depth_pred - test_df["depth"].values),
    })

    csv_path = os.path.join(out_dir, "test_predictions.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved test predictions to {csv_path}")

    # Filter cracked beams (true == 1) for clean crack-space comparison
    cracked = results_df[results_df["true_is_cracked"] == 1].reset_index(drop=True)
    true_coords = cracked[["true_xc", "true_depth", "true_sigma"]].values
    pred_coords = cracked[["pred_xc", "pred_depth", "pred_sigma"]].values

    acc = (results_df["pred_is_cracked"] == results_df["true_is_cracked"]).mean() * 100
    xc_mae = cracked["xc_abs_err"].mean() * 100
    depth_mae = cracked["depth_abs_err"].mean() * 100
    print(f"Test Accuracy: {acc:.2f}% | Cracked Loc MAE: {xc_mae:.2f}% | Depth MAE: {depth_mae:.2f}%")

    # 5. Export VTK files
    print("\nExporting VTK files for ParaView...")
    common_scalars = {
        "sample_id": (cracked["id"].values, "int"),
        "xc_abs_err": (cracked["xc_abs_err"].values, "float"),
        "depth_abs_err": (cracked["depth_abs_err"].values, "float"),
    }

    export_pointcloud_vtk(
        true_coords,
        {**common_scalars, "is_pred": (np.zeros(len(cracked)), "float")},
        os.path.join(vtk_dir, "test_true_cracks.vtk"),
        "True Cracks (Test Set)",
    )
    export_pointcloud_vtk(
        pred_coords,
        {**common_scalars, "is_pred": (np.ones(len(cracked)), "float")},
        os.path.join(vtk_dir, "test_pred_cracks.vtk"),
        "Predicted Cracks (Test Set)",
    )
    export_error_lines_vtk(
        true_coords,
        pred_coords,
        common_scalars,
        os.path.join(vtk_dir, "test_true_vs_pred_lines.vtk"),
        "True vs Predicted Crack Error Vectors",
    )


if __name__ == "__main__":
    main()