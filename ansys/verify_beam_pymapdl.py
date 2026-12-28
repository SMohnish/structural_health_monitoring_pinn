import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl


def solve_in_mapdl(mapdl, L, q, EI0, is_cracked, xc, depth, sigma, n_elem=60):
    """Solves a 1D simply supported beam with spatially varying EI(x) using BEAM188."""
    mapdl.clear()
    mapdl.prep7()

    # Slender square cross-section to minimize Timoshenko shear effects
    b = 0.05
    h = 0.05
    I_sec = (b * h ** 3) / 12.0

    mapdl.et(1, "BEAM188")
    mapdl.sectype(1, "BEAM", "RECT")
    mapdl.secdata(b, h)

    # Create nodes along X
    x_nodes = np.linspace(0.0, L, n_elem + 1)
    for i, x in enumerate(x_nodes, start=1):
        mapdl.n(i, x, 0.0, 0.0)

    # Assigns element-wise Young's modulus to match EI(x_mid)
    for e in range(n_elem):
        x_mid_rel = (e + 0.5) / n_elem
        if is_cracked == 1:
            ei = EI0 * (1.0 - depth * np.exp(-0.5 * ((x_mid_rel - xc) / sigma) ** 2))
        else:
            ei = EI0

        mat_id = e + 1
        E_val = ei / I_sec
        mapdl.mp("EX", mat_id, E_val)
        mapdl.mp("PRXY", mat_id, 0.30)
        mapdl.mat(mat_id)
        mapdl.e(e + 1, e + 2)

    # Simply supported boundary conditions in XY plane
    # Left end: pin (UX, UY, UZ, ROTX, ROTY = 0; ROTZ free)
    mapdl.d(1, "UX", 0.0)
    mapdl.d(1, "UY", 0.0)
    mapdl.d(1, "UZ", 0.0)
    mapdl.d(1, "ROTX", 0.0)
    mapdl.d(1, "ROTY", 0.0)

    # Right end: roller (UY, UZ, ROTX, ROTY = 0; UX, ROTZ free)
    mapdl.d(n_elem + 1, "UY", 0.0)
    mapdl.d(n_elem + 1, "UZ", 0.0)
    mapdl.d(n_elem + 1, "ROTX", 0.0)
    mapdl.d(n_elem + 1, "ROTY", 0.0)

    # mapdl.f overwrites instead of adding, so apply each node's total load once
    elem_len = L / n_elem
    for i in range(1, n_elem + 2):
        if i == 1 or i == n_elem + 1:
            mapdl.f(i, "FY", q * elem_len / 2.0)
        else:
            mapdl.f(i, "FY", q * elem_len)

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.post1()
    mapdl.set("LAST")

    w_mapdl = np.array([mapdl.get_value("NODE", i, "U", "Y") for i in range(1, n_elem + 2)])
    return x_nodes / L, w_mapdl


def verify_sample(mapdl, row, truth_df, out_dir):
    sid = int(row["id"])
    L = float(row["L"])
    q = float(row["q"])
    EI0 = float(row["EI0"])
    is_cracked = int(row["is_cracked"])
    xc = float(row["x_crack_rel"])
    depth = float(row["depth"])
    sigma = float(row["sigma"])

    label = "Cracked" if is_cracked == 1 else "Healthy"
    print(f"\nVerifying Sample ID={sid} ({label}) | L={L:.3f}, q={q:.3f}, EI0={EI0:.3f}")

    t_df = truth_df[truth_df["id"] == sid].sort_values("x_rel")
    x_rel_cpp = t_df["x_rel"].values
    w_cpp = t_df["w"].values

    x_rel_ansys, w_ansys = solve_in_mapdl(
        mapdl, L, q, EI0, is_cracked, xc, depth, sigma, n_elem=len(x_rel_cpp) - 1
    )

    rel_l2 = np.linalg.norm(w_ansys - w_cpp) / np.linalg.norm(w_cpp) * 100.0
    max_abs_err = np.max(np.abs(w_ansys - w_cpp))
    print(f"  Max Abs Error : {max_abs_err:.6e}")
    print(f"  Rel L2 Error  : {rel_l2:.4f}%")

    # Save individual comparison plot
    plt.figure(figsize=(8, 5), dpi=180)
    plt.plot(x_rel_cpp, w_cpp, "k-", lw=2.2, label="C++ FEM Solver")
    plt.plot(x_rel_ansys, w_ansys, "r--", lw=2.0, label="ANSYS MAPDL (BEAM188)")
    plt.title(f"C++ FEM vs PyMAPDL — Sample {sid} ({label}) | Rel L2 Err: {rel_l2:.3f}%")
    plt.xlabel("Normalized Position (x / L)")
    plt.ylabel("Deflection w")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"verify_mapdl_id{sid}_{label.lower()}.png")
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"  Saved plot to {out_path}")

    return {"id": sid, "type": label, "max_abs_err": max_abs_err, "rel_l2_pct": rel_l2}


def main():
    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    samples = pd.read_csv("data/dataset_samples.csv")
    truth = pd.read_csv("data/dataset_truth.csv")

    # Select 5 samples: 2 healthy + 3 cracked (deterministic seed)
    healthy_samples = samples[samples["is_cracked"] == 0].sample(n=2, random_state=42)
    cracked_samples = samples[samples["is_cracked"] == 1].sample(n=3, random_state=42)
    to_verify = pd.concat([healthy_samples, cracked_samples]).reset_index(drop=True)

    results = []
    print("Launching ANSYS MAPDL...")
    mapdl = launch_mapdl(run_location="outputs/mapdl_run", override=True)
    try:
        for _, row in to_verify.iterrows():
            res = verify_sample(mapdl, row, truth, out_dir)
            results.append(res)
    finally:
        mapdl.exit()
        print("\nMAPDL exited cleanly.")

    # Print final summary table and save to CSV in outputs/
    res_df = pd.DataFrame(results)
    print("\n=== PyMAPDL Verification Summary (5 Samples) ===")
    print(res_df.to_string(index=False))
    print(f"\nMean Rel L2 Error: {res_df['rel_l2_pct'].mean():.4f}%")

    csv_path = os.path.join(out_dir, "verify_mapdl_summary.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved summary CSV to {csv_path}")


if __name__ == "__main__":
    main()