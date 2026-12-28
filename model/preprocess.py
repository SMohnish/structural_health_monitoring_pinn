import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def healthy_deflection(x_rel, L, q, EI0):
    """Exact analytical Euler-Bernoulli deflection for a simply supported beam under uniform load q."""
    return (q * (L ** 4) / (24.0 * EI0)) * (x_rel ** 4 - 2.0 * x_rel ** 3 + x_rel)


def build_feature_table(samples_path="data/dataset_samples.csv", sensors_path="data/dataset_sensors.csv"):
    meta = pd.read_csv(samples_path)
    sensors = pd.read_csv(sensors_path)

    sensors_sorted = sensors.sort_values(["id", "x_rel"]).copy()
    sensors_sorted["s_idx"] = sensors_sorted.groupby("id").cumcount()

    w_pivot = sensors_sorted.pivot(index="id", columns="s_idx", values="w_noisy")
    x_pivot = sensors_sorted.pivot(index="id", columns="s_idx", values="x_rel")
    n_sensors = w_pivot.shape[1]

    w_pivot.columns = [f"w_{i}" for i in range(n_sensors)]
    x_pivot.columns = [f"x_{i}" for i in range(n_sensors)]

    df = meta.merge(w_pivot, on="id").merge(x_pivot, on="id").reset_index(drop=True)

    delta_cols = []
    norm_w_cols = []
    w_h_max = (5.0 * df["q"].values * (df["L"].values ** 4)) / (384.0 * df["EI0"].values)

    for i in range(n_sensors):
        xr = df[f"x_{i}"].values
        w_n = df[f"w_{i}"].values
        w_h = healthy_deflection(xr, df["L"].values, df["q"].values, df["EI0"].values)

        dw_col = f"dw_{i}"
        nw_col = f"nw_{i}"
        df[dw_col] = (w_n - w_h) / w_h_max
        df[nw_col] = w_n / w_h_max
        delta_cols.append(dw_col)
        norm_w_cols.append(nw_col)

    if "is_cracked" not in df.columns:
        df["is_cracked"] = (df["depth"] > 0).astype(np.float32)
    else:
        df["is_cracked"] = df["is_cracked"].astype(np.float32)

    feature_cols = ["L", "q", "EI0"] + norm_w_cols + delta_cols
    return df, feature_cols


def export_pointcloud_vtk(df, out_path, title="Beam SHM Point Cloud"):
    """
    Export a split dataframe as a legacy ASCII VTK POLYDATA point cloud for ParaView.
    3D Coordinates: (x_crack_rel, depth, sigma) -> healthy beams cluster at (0, 0, 0).
    Point Data: is_cracked, L, q, EI0, sample_id
    """
    n_pts = len(df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{title}\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n")

        for _, row in df.iterrows():
            f.write(f"{row['x_crack_rel']:.6f} {row['depth']:.6f} {row['sigma']:.6f}\n")

        f.write(f"\nVERTICES {n_pts} {n_pts * 2}\n")
        for i in range(n_pts):
            f.write(f"1 {i}\n")

        f.write(f"\nPOINT_DATA {n_pts}\n")

        for col, dtype in [
            ("is_cracked", "float"),
            ("L", "float"),
            ("q", "float"),
            ("EI0", "float"),
            ("id", "int"),
        ]:
            f.write(f"SCALARS {col} {dtype} 1\n")
            f.write("LOOKUP_TABLE default\n")
            for val in df[col].values:
                f.write(f"{val}\n")

    print(f"  Exported VTK point cloud ({n_pts} pts): {out_path}")


def main():
    processed_dir = "data/processed"
    out_dir = "outputs_generalised"
    vtk_dir = os.path.join(out_dir, "vtk")
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(vtk_dir, exist_ok=True)

    df, feature_cols = build_feature_table()
    has_both_classes = df["is_cracked"].nunique() > 1
    stratify_col = df["is_cracked"] if has_both_classes else None

    # Shuffled stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, shuffle=True, stratify=stratify_col
    )
    stratify_temp = temp_df["is_cracked"] if has_both_classes else None
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, shuffle=True, stratify=stratify_temp
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Fit StandardScaler ONLY on training features
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols].values)
    val_scaled = scaler.transform(val_df[feature_cols].values)
    test_scaled = scaler.transform(test_df[feature_cols].values)

    # Save scaled feature columns with "scaled_" prefix or replace them directly
    for idx, col in enumerate(feature_cols):
        train_df[f"s_{col}"] = train_scaled[:, idx]
        val_df[f"s_{col}"] = val_scaled[:, idx]
        test_df[f"s_{col}"] = test_scaled[:, idx]

    scaled_cols = [f"s_{col}" for col in feature_cols]

    # Save processed splits & scaler metadata
    train_df.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(processed_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(processed_dir, "test.csv"), index=False)

    joblib.dump(scaler, os.path.join(out_dir, "scaler.joblib"))
    with open(os.path.join(processed_dir, "feature_cols.json"), "w") as f:
        json.dump({"raw": feature_cols, "scaled": scaled_cols}, f, indent=2)

    print(f"Saved processed splits to {processed_dir}/")
    print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"  Cracked ratio -> Train: {train_df['is_cracked'].mean():.2%} | Val: {val_df['is_cracked'].mean():.2%} | Test: {test_df['is_cracked'].mean():.2%}")

    # Export separate VTK point clouds for Train, Val, and Test
    print("\nExporting VTK point clouds...")
    export_pointcloud_vtk(train_df, os.path.join(vtk_dir, "train_pointcloud.vtk"), "Train Split")
    export_pointcloud_vtk(val_df, os.path.join(vtk_dir, "val_pointcloud.vtk"), "Val Split")
    export_pointcloud_vtk(test_df, os.path.join(vtk_dir, "test_pointcloud.vtk"), "Test Split")


if __name__ == "__main__":
    main()