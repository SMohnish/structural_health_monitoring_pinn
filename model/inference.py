import os
import joblib
import numpy as np
import pandas as pd
import torch

from train_model import GeneralisedBeamNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def healthy_deflection(x_rel, L, q, EI0):
    """Exact analytical Euler-Bernoulli deflection for a simply supported beam under uniform load q."""
    return (q * (L ** 4) / (24.0 * EI0)) * (x_rel ** 4 - 2.0 * x_rel ** 3 + x_rel)


def export_3d_beam_pointcloud_vtk(
    L, q, EI0, is_cracked, xc, depth, sigma,
    out_path,
    nx=120, ny=6, nz=6,
    beam_width=0.18, beam_height=0.18,
    deflect_scale=1.0,
):
    """
    Generate a 3D beam-shaped point cloud (.vtk) colored by predicted stiffness EI(x)
    and crack damage percentage so the beam shape & crack zone are clearly visible in ParaView.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    xs = np.linspace(0.0, L, nx)
    ys = np.linspace(-beam_height / 2.0, beam_height / 2.0, ny)
    zs = np.linspace(-beam_width / 2.0, beam_width / 2.0, nz)

    points = []
    ei_vals = []
    damage_pct_vals = []
    deflection_vals = []

    for x in xs:
        xr = x / L
        w = healthy_deflection(xr, L, q, EI0)
        if is_cracked == 1:
            z_g = (xr - xc) / max(sigma, 1e-6)
            dmg = depth * np.exp(-0.5 * z_g * z_g)
        else:
            dmg = 0.0

        ei = EI0 * (1.0 - dmg)
        y_shift = -w * deflect_scale  # negative so beam bends downward

        for y0 in ys:
            for z0 in zs:
                points.append((x, y0 + y_shift, z0))
                ei_vals.append(ei)
                damage_pct_vals.append(dmg * 100.0)
                deflection_vals.append(w)

    n_pts = len(points)
    with open(out_path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("3D Predicted Beam Point Cloud\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n")

        for px, py, pz in points:
            f.write(f"{px:.6f} {py:.6f} {pz:.6f}\n")

        f.write(f"\nVERTICES {n_pts} {n_pts * 2}\n")
        for i in range(n_pts):
            f.write(f"1 {i}\n")

        f.write(f"\nPOINT_DATA {n_pts}\n")
        for name, vals in [
            ("EI_pred", ei_vals),
            ("damage_pct", damage_pct_vals),
            ("deflection_w", deflection_vals),
        ]:
            f.write(f"SCALARS {name} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for v in vals:
                f.write(f"{v:.6f}\n")

    print(f"  Exported 3D beam point cloud ({n_pts} pts): {out_path}")


def predict_and_export(model, scaler, label, row, sensors_df, out_dir):
    sid = int(row["id"])
    L = float(row["L"])
    q = float(row["q"])
    EI0 = float(row["EI0"])

    s_df = sensors_df[sensors_df["id"] == sid].sort_values("x_rel")
    sensor_x_rel = s_df["x_rel"].values
    sensor_w_noisy = s_df["w_noisy"].values

    # Exact same 19 features built in preprocessing.py:
    # [L, q, EI0, nw_0..nw_7, dw_0..dw_7]
    w_h_max = (5.0 * q * (L ** 4)) / (384.0 * EI0)
    w_h = healthy_deflection(sensor_x_rel, L, q, EI0)
    nw = sensor_w_noisy / w_h_max
    dw = (sensor_w_noisy - w_h) / w_h_max

    raw_features = np.concatenate([[L, q, EI0], nw, dw]).reshape(1, -1)
    scaled_features = scaler.transform(raw_features)

    x_tensor = torch.tensor(scaled_features, dtype=torch.float32, device=device)
    with torch.no_grad():
        logit, pred_reg = model(x_tensor)
        prob = torch.sigmoid(logit).item()
        pred_xc, pred_depth, pred_sigma = pred_reg.cpu().numpy()[0]

    pred_is_cracked = 1 if prob >= 0.5 else 0
    if pred_is_cracked == 0:
        pred_xc, pred_depth, pred_sigma = 0.0, 0.0, 0.0

    true_is_cracked = int(row["is_cracked"])
    true_xc = float(row["x_crack_rel"])
    true_depth = float(row["depth"])
    true_sigma = float(row["sigma"])

    print(f"\n=== {label} Beam — Sample ID {sid} ===")
    print(f"Beam Specs  : L={L:.3f} m | q={q:.3f} | EI0={EI0:.3f}")
    print(f"Crack Prob  : {prob * 100:.2f}% -> Predicted: {'CRACKED' if pred_is_cracked else 'HEALTHY'} (True: {'CRACKED' if true_is_cracked else 'HEALTHY'})")
    print(f"{'Parameter':<14} {'True':>10} {'Predicted':>10} {'Abs Error':>10}")
    print("-" * 48)
    print(f"{'x_crack (x/L)':<14} {true_xc:>10.4f} {pred_xc:>10.4f} {abs(pred_xc - true_xc):>10.4f}")
    print(f"{'depth (d)':<14} {true_depth:>10.4f} {pred_depth:>10.4f} {abs(pred_depth - true_depth):>10.4f}")
    print(f"{'width (sigma)':<14} {true_sigma:>10.4f} {pred_sigma:>10.4f} {abs(pred_sigma - true_sigma):>10.4f}")

    vtk_path = os.path.join(out_dir, "vtk", f"beam_3d_{label.lower()}_id{sid}.vtk")
    export_3d_beam_pointcloud_vtk(
        L=L, q=q, EI0=EI0,
        is_cracked=pred_is_cracked, xc=pred_xc, depth=pred_depth, sigma=pred_sigma,
        out_path=vtk_path,
        deflect_scale=1.0,
    )


def main():
    out_dir = "outputs_generalised"
    scaler = joblib.load(os.path.join(out_dir, "scaler.joblib"))

    # Load saved weights into the imported architecture
    model = GeneralisedBeamNet(in_dim=19, dropout=0.15).to(device)
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_generalised_net.pt"), map_location=device))
    model.eval()

    samples = pd.read_csv("data/dataset_samples.csv")
    sensors = pd.read_csv("data/dataset_sensors.csv")

    # Pick 1 Healthy beam and 1 Cracked beam
    healthy_row = samples[samples["is_cracked"] == 0].iloc[0]
    cracked_row = samples[samples["is_cracked"] == 1].iloc[0]

    predict_and_export(model, scaler, "Healthy", healthy_row, sensors, out_dir)
    predict_and_export(model, scaler, "Cracked", cracked_row, sensors, out_dir)


if __name__ == "__main__":
    main()