import os
import numpy as np
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl


def solve_in_mapdl(mapdl, L, q, EI0, is_cracked, xc, depth, sigma, n_elem=60):
    """Run a 1D simply supported beam with varying EI(x) in ANSYS BEAM188."""
    mapdl.clear()
    mapdl.prep7()

    # small square section to keep shear deformation negligible
    b = 0.05
    h = 0.05
    I_sec = (b * h ** 3) / 12.0

    mapdl.et(1, "BEAM188")
    mapdl.sectype(1, "BEAM", "RECT")
    mapdl.secdata(b, h)

    x_nodes = np.linspace(0.0, L, n_elem + 1)
    for i, x in enumerate(x_nodes, start=1):
        mapdl.n(i, x, 0.0, 0.0)

    ei_elem = np.zeros(n_elem)
    for e in range(n_elem):
        x_mid_rel = (e + 0.5) / n_elem
        if is_cracked == 1:
            ei = EI0 * (1.0 - depth * np.exp(-0.5 * ((x_mid_rel - xc) / max(sigma, 1e-6)) ** 2))
        else:
            ei = EI0
        ei_elem[e] = ei

        mat_id = e + 1
        E_val = ei / I_sec
        mapdl.mp("EX", mat_id, E_val)
        mapdl.mp("PRXY", mat_id, 0.30)
        mapdl.mat(mat_id)
        mapdl.e(e + 1, e + 2)

    # simply supported boundary conditions
    mapdl.d(1, "UX", 0.0)
    mapdl.d(1, "UY", 0.0)
    mapdl.d(1, "UZ", 0.0)
    mapdl.d(1, "ROTX", 0.0)
    mapdl.d(1, "ROTY", 0.0)

    mapdl.d(n_elem + 1, "UY", 0.0)
    mapdl.d(n_elem + 1, "UZ", 0.0)
    mapdl.d(n_elem + 1, "ROTX", 0.0)
    mapdl.d(n_elem + 1, "ROTY", 0.0)

    # apply total nodal load once since mapdl.f overwrites previous values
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
    x_mid_rel = (np.arange(n_elem) + 0.5) / n_elem
    return x_nodes / L, w_mapdl, x_mid_rel, ei_elem


def main():
    out_dir = "outputs_generalised"
    os.makedirs(out_dir, exist_ok=True)

    # sample ID 0 (cracked) and sample ID 1 (healthy) values from inference.py
    L_0, q_0, EI0_0 = 2.778, 1.528, 11.995
    true_0 = dict(is_cracked=1, xc=0.2469, depth=0.1797, sigma=0.0588)
    pred_0 = dict(is_cracked=1, xc=0.3170, depth=0.2158, sigma=0.0373)

    # sample ID 1 (healthy)
    L_1, q_1, EI0_1 = 2.375, 0.957, 14.346
    true_1 = dict(is_cracked=0, xc=0.0, depth=0.0, sigma=0.0)

    print("Launching ANSYS MAPDL...")
    mapdl = launch_mapdl(run_location="outputs_generalised/mapdl_verify_run", override=True)

    try:
        # compare true vs predicted crack response for sample ID 0 in MAPDL
        print("\nSolving Sample ID 0 (True Crack) in MAPDL...")
        x_rel, w_true, x_mid, ei_true = solve_in_mapdl(mapdl, L_0, q_0, EI0_0, **true_0)

        print("Solving Sample ID 0 (Predicted Crack) in MAPDL...")
        _, w_pred, _, ei_pred = solve_in_mapdl(mapdl, L_0, q_0, EI0_0, **pred_0)

        rel_l2_0 = np.linalg.norm(w_pred - w_true) / np.linalg.norm(w_true) * 100.0
        max_abs_0 = np.max(np.abs(w_pred - w_true))
        print(f"\n=== PyMAPDL Verification: Cracked Beam ID 0 ===")
        print(f"  Max |w_pred - w_true| : {max_abs_0:.6e} m")
        print(f"  Deflection Rel L2 Err : {rel_l2_0:.4f}%")

        # plot deflection and EI(x) comparison for sample ID 0
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), dpi=180, sharex=True)
        ax1.plot(x_rel, w_true, "k-", lw=2.2, label="MAPDL — True Crack")
        ax1.plot(x_rel, w_pred, "r--", lw=2.0, label="MAPDL — Predicted Crack")
        ax1.set_ylabel("Deflection w (m)")
        ax1.set_title(f"PyMAPDL Verification — Sample ID 0 (Cracked) | Rel L2 Err: {rel_l2_0:.4f}%")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(x_mid, ei_true, "b-", lw=2.2, label=f"True EI(x) (xc={true_0['xc']:.3f}, d={true_0['depth']:.3f})")
        ax2.plot(x_mid, ei_pred, "r--", lw=2.0, label=f"Pred EI(x) (xc={pred_0['xc']:.3f}, d={pred_0['depth']:.3f})")
        ax2.set_xlabel("Normalized Position (x / L)")
        ax2.set_ylabel("Flexural Rigidity EI(x)")
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        p0 = os.path.join(out_dir, "verify_pred_mapdl_id0.png")
        plt.savefig(p0, dpi=180)
        plt.close()
        print(f"  Saved plot to {p0}")

        # compare healthy MAPDL deflection for sample ID 1 against analytical curve
        print("\nSolving Sample ID 1 (Healthy) in MAPDL...")
        x_rel_1, w_h_mapdl, _, _ = solve_in_mapdl(mapdl, L_1, q_1, EI0_1, **true_1)
        w_h_exact = (q_1 * (L_1 ** 4) / (24.0 * EI0_1)) * (x_rel_1 ** 4 - 2.0 * x_rel_1 ** 3 + x_rel_1)
        rel_l2_1 = np.linalg.norm(w_h_mapdl - w_h_exact) / np.linalg.norm(w_h_exact) * 100.0
        print(f"\n=== PyMAPDL Verification: Healthy Beam ID 1 ===")
        print(f"  MAPDL vs Exact Healthy Rel L2 Err : {rel_l2_1:.4f}%")

        plt.figure(figsize=(8, 5), dpi=180)
        plt.plot(x_rel_1, w_h_exact, "k-", lw=2.2, label="Analytical Healthy Beam")
        plt.plot(x_rel_1, w_h_mapdl, "g--", lw=2.0, label="MAPDL — Predicted Healthy")
        plt.title(f"PyMAPDL Verification — Sample ID 1 (Healthy) | Rel L2 Err: {rel_l2_1:.4f}%")
        plt.xlabel("Normalized Position (x / L)")
        plt.ylabel("Deflection w (m)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        p1 = os.path.join(out_dir, "verify_pred_mapdl_id1.png")
        plt.savefig(p1, dpi=180)
        plt.close()
        print(f"  Saved plot to {p1}")

    finally:
        mapdl.exit()
        print("\nMAPDL exited cleanly.")


if __name__ == "__main__":
    main()