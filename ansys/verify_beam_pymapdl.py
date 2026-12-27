import os
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

N_ELEM = 60
SAMPLE_IDS = [0, 100, 250, 500, 750]


def get_EI(x_rel, row):
    d = (x_rel - row["x_crack_rel"]) / row["width_rel"]
    return row["EI0"] * (1.0 - row["depth"] * np.exp(-d * d))


def solve_in_ansys(mapdl, row):
    L = row["L"]
    q = row["q"]
    le = L / N_ELEM

    mapdl.clear()
    mapdl.prep7()

    mapdl.et(1, "BEAM188")
    mapdl.sectype(1, "BEAM", "RECT")
    # 1x1 square section -> Izz = (1 * 1^3) / 12 = 1/12
    mapdl.secdata(0.1,1.0)

    for i in range(N_ELEM + 1):
        mapdl.n(i + 1, i * le, 0.0, 0.0)

    for e in range(N_ELEM):
        mat_id = e + 1
        x_rel_mid = (e + 0.5) / N_ELEM
        EI_e = get_EI(x_rel_mid, row)
        # Multiply by 12 so E * Izz = (EI_e * 12) * (1/12) = EI_e
        mapdl.mp("EX", mat_id, EI_e * 12000.0)
        mapdl.mp("PRXY", mat_id, 0.3)
        mapdl.mat(mat_id)
        mapdl.e(e + 1, e + 2)

    mapdl.d(1, "UX", 0.0)
    mapdl.d(1, "UY", 0.0)
    mapdl.d(N_ELEM + 1, "UY", 0.0)
    mapdl.d("ALL", "UZ", 0.0)
    mapdl.d("ALL", "ROTX", 0.0)
    mapdl.d("ALL", "ROTY", 0.0)

    mapdl.sfbeam("ALL", 2, "PRES", -q)

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set("LAST")
    w_ansys = mapdl.post_processing.nodal_displacement("Y")
    return np.array(w_ansys[: N_ELEM + 1])


def main():
    meta = pd.read_csv("data/dataset_samples.csv")
    truth = pd.read_csv("data/dataset_truth.csv")

    mapdl = launch_mapdl(nproc=4, override=True, cleanup_on_exit=True)
    results = []

    try:
        print(f"{'ID':>4} | {'L':>5} | {'q':>5} | {'EI0':>5} | {'Rel L2 Err':>12} | {'Max w (C++)':>12} | {'Max w (ANSYS)':>13}")
        print("-" * 74)

        for sid in SAMPLE_IDS:
            row = meta[meta["id"] == sid].iloc[0]
            w_cpp = truth[truth["id"] == sid].sort_values("x_rel")["w"].values
            w_ansys = solve_in_ansys(mapdl, row)

            rel_l2 = np.linalg.norm(w_cpp - w_ansys) / np.linalg.norm(w_ansys)
            print(
                f"{sid:4d} | {row['L']:5.2f} | {row['q']:5.2f} | {row['EI0']:5.2f} | "
                f"{rel_l2*100:11.3f}% | {w_cpp.max():12.6f} | {w_ansys.max():13.6f}"
            )

            for i, (wc, wa) in enumerate(zip(w_cpp, w_ansys)):
                results.append(
                    {
                        "id": sid,
                        "x_rel": i / N_ELEM,
                        "w_cpp": wc,
                        "w_ansys": wa,
                    }
                )
    finally:
        mapdl.exit()

    os.makedirs("data", exist_ok=True)
    pd.DataFrame(results).to_csv("data/ansys_verification.csv", index=False)
    print("\nSaved data/ansys_verification.csv")


if __name__ == "__main__":
    main()