import os
import copy
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, layers, final_activation=None):
        super().__init__()
        net = []
        for i in range(len(layers) - 1):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                net.append(nn.Tanh())
        if final_activation is not None:
            net.append(final_activation)
        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class InverseBeamPINN(nn.Module):
    def __init__(self, EI0, w_scale, init_xc=0.5):
        super().__init__()
        self.EI0 = EI0
        self.w_scale = w_scale
        self.w_net = MLP([1, 32, 32, 32, 1])

        init_xc_clamped = float(np.clip(init_xc, 0.05, 0.95))
        raw_xc_val = float(np.log(init_xc_clamped / (1.0 - init_xc_clamped)))
        self.raw_xc = nn.Parameter(torch.tensor(raw_xc_val))
        self.raw_depth = nn.Parameter(torch.tensor(-0.5))  # ~0.30 initial dip
        self.raw_sigma = nn.Parameter(torch.tensor(-2.0))  # narrow crack width

    def forward_w(self, x_rel):
        return self.w_net(x_rel) * self.w_scale

    def get_crack_params(self):
        xc = torch.sigmoid(self.raw_xc)
        depth = 0.80 * torch.sigmoid(self.raw_depth)
        sigma = 0.015 + 0.05 * torch.sigmoid(self.raw_sigma)
        return xc, depth, sigma

    def forward_ei(self, x_rel):
        xc, depth, sigma = self.get_crack_params()
        crack = depth * torch.exp(-0.5 * ((x_rel - xc) / sigma) ** 2)
        return self.EI0 * (1.0 - crack)


def beam_pde_residual(model, x_rel, L, q):
    x_rel.requires_grad_(True)
    w = model.forward_w(x_rel)
    EI = model.forward_ei(x_rel)

    w_x = torch.autograd.grad(w, x_rel, grad_outputs=torch.ones_like(w), create_graph=True)[0] / L
    w_xx = torch.autograd.grad(w_x, x_rel, grad_outputs=torch.ones_like(w_x), create_graph=True)[0] / L

    moment = EI * w_xx
    m_x = torch.autograd.grad(moment, x_rel, grad_outputs=torch.ones_like(moment), create_graph=True)[0] / L
    m_xx = torch.autograd.grad(m_x, x_rel, grad_outputs=torch.ones_like(m_x), create_graph=True)[0] / L

    pde_res = m_xx - q
    return pde_res, moment


def compute_loss(model, x_s, w_s, x_col, x_bc, L, q, w_scale):
    w_pred_s = model.forward_w(x_s)
    loss_data = torch.mean(((w_pred_s - w_s) / w_scale) ** 2)

    pde_res, _ = beam_pde_residual(model, x_col, L, q)
    loss_pde = torch.mean((pde_res / q) ** 2)

    w_bc = model.forward_w(x_bc)
    _, moment_bc = beam_pde_residual(model, x_bc, L, q)
    loss_bc = torch.mean((w_bc / w_scale) ** 2) + torch.mean((moment_bc / (q * L * L)) ** 2)

    loss = 100.0 * loss_data + 5.0 * loss_pde + 20.0 * loss_bc
    return loss, loss_data, loss_pde, loss_bc


def save_training_diagnostics(sid, row, history, multistar_results, x_res_np, pde_res_np, out_dir):
    xc_true = float(row["x_crack_rel"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)
    epochs = history["epoch"]

    # 1. Loss Curves
    axes[0, 0].semilogy(epochs, history["total"], lw=2, label="Total Loss")
    axes[0, 0].semilogy(epochs, history["data"], lw=1.6, label="Data Loss")
    axes[0, 0].semilogy(epochs, history["pde"], lw=1.6, label="PDE Loss")
    axes[0, 0].semilogy(epochs, history["bc"], lw=1.6, label="BC Loss")
    axes[0, 0].set_title("Training Loss History (Log Scale)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3, which="both")

    # 2. Crack Parameter Evolution
    axes[0, 1].plot(epochs, history["xc"], color="tab:blue", lw=2, label="Pred Crack Center (xc)")
    axes[0, 1].axhline(xc_true, color="tab:blue", ls=":", lw=1.5, label=f"True xc ({xc_true:.3f})")
    axes[0, 1].plot(epochs, history["depth"], color="tab:orange", lw=2, label="Crack Depth (d)")
    axes[0, 1].plot(epochs, history["sigma"], color="tab:green", lw=2, label="Crack Width (sigma)")
    axes[0, 1].set_title("Crack Parameter Convergence")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Parameter Value")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    # 3. Multi-Start Candidate Comparison
    labels = [f"{r['init_xc']:.2f}" for r in multistar_results]
    losses = [r["loss"] for r in multistar_results]
    best_idx = int(np.argmin(losses))
    colors = ["tab:green" if i == best_idx else "tab:gray" for i in range(len(losses))]
    axes[1, 0].bar(labels, losses, color=colors, edgecolor="black", alpha=0.85)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Stage 1: Multi-Start Initial xc Search (Green = Best)")
    axes[1, 0].set_xlabel("Initial Crack Position (x / L)")
    axes[1, 0].set_ylabel("Stage-1 Final Loss (Log)")
    axes[1, 0].grid(alpha=0.3, axis="y")

    # 4. Normalized PDE Residual along the Beam
    axes[1, 1].plot(x_res_np, np.abs(pde_res_np), color="tab:purple", lw=1.8, label="|M''(x) - q| / q")
    axes[1, 1].fill_between(x_res_np, 0, np.abs(pde_res_np), color="tab:purple", alpha=0.2)
    axes[1, 1].axvline(xc_true, color="blue", ls=":", label=f"True Crack ({xc_true:.2f})")
    axes[1, 1].set_title("Final Normalized PDE Residual Profile")
    axes[1, 1].set_xlabel("Normalized Position (x / L)")
    axes[1, 1].set_ylabel("Normalized |Residual|")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f"Inverse PINN Training Diagnostics — Sample ID {sid}", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"training_diagnostics_id{sid}.png")
    plt.savefig(out_path, dpi=180)
    print(f"Saved training diagnostics plot to {out_path}")
    plt.show()


def save_evaluation_plots(sid, row, s_df, pred_df, out_dir):
    truth = pd.read_csv("data/dataset_truth.csv")
    t_df = truth[truth["id"] == sid].sort_values("x_rel")

    x_eval = pred_df["x_rel"].values
    w_true_interp = np.interp(x_eval, t_df["x_rel"], t_df["w"])
    ei_true_interp = np.interp(x_eval, t_df["x_rel"], t_df["EI_true"])

    w_rel_l2 = np.linalg.norm(pred_df["w_pred"] - w_true_interp) / np.linalg.norm(w_true_interp) * 100
    ei_rel_l2 = np.linalg.norm(pred_df["EI_pred"] - ei_true_interp) / np.linalg.norm(ei_true_interp) * 100

    xc_true = float(row["x_crack_rel"])
    xc_pred = float(pred_df.loc[pred_df["EI_pred"].idxmin(), "x_rel"])
    loc_err_pct = abs(xc_pred - xc_true) * 100

    EI0 = float(row["EI0"])
    w_abs_err = np.abs(pred_df["w_pred"].values - w_true_interp)
    ei_pct_err = np.abs(pred_df["EI_pred"].values - ei_true_interp) / EI0 * 100.0

    print("\n=== Evaluation Summary ===")
    print(f"Crack Location (x/L): True = {xc_true:.3f} | Pred = {xc_pred:.3f} | Err = {loc_err_pct:.2f}%")
    print(f"Deflection Rel L2:    {w_rel_l2:.3f}%")
    print(f"Stiffness  Rel L2:    {ei_rel_l2:.3f}%")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)

    # 1. Deflection w(x)
    axes[0, 0].plot(t_df["x_rel"], t_df["w"], "k-", lw=2, label="True C++ FEM")
    axes[0, 0].plot(x_eval, pred_df["w_pred"], "--", color="tab:orange", lw=2, label="Inverse PINN")
    axes[0, 0].scatter(s_df["x_rel"], s_df["w_noisy"], c="red", s=40, zorder=5, label="Noisy Sensors")
    axes[0, 0].set_title(f"Deflection w(x) — L2 Err: {w_rel_l2:.2f}%")
    axes[0, 0].set_xlabel("Normalized Position (x / L)")
    axes[0, 0].set_ylabel("Deflection w")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    # 2. Flexural Rigidity EI(x)
    axes[0, 1].plot(t_df["x_rel"], t_df["EI_true"], "b-", lw=2, label="True EI(x)")
    axes[0, 1].plot(x_eval, pred_df["EI_pred"], "--", color="tab:orange", lw=2, label="PINN Reconstructed EI(x)")
    axes[0, 1].axvline(xc_true, color="blue", ls=":", alpha=0.6, label=f"True Crack ({xc_true:.2f})")
    axes[0, 1].axvline(xc_pred, color="tab:orange", ls=":", alpha=0.8, label=f"Pred Crack ({xc_pred:.2f})")
    axes[0, 1].set_title(f"Stiffness EI(x) — Loc Err: {loc_err_pct:.2f}% | EI L2: {ei_rel_l2:.2f}%")
    axes[0, 1].set_xlabel("Normalized Position (x / L)")
    axes[0, 1].set_ylabel("Flexural Rigidity EI(x)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    # 3. Pointwise Deflection Error
    axes[1, 0].fill_between(x_eval, 0, w_abs_err, color="tab:blue", alpha=0.25)
    axes[1, 0].plot(x_eval, w_abs_err, color="tab:blue", lw=1.8, label="|w_pred - w_true|")
    axes[1, 0].set_title("Pointwise Deflection Absolute Error")
    axes[1, 0].set_xlabel("Normalized Position (x / L)")
    axes[1, 0].set_ylabel("Absolute Error |Δw|")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    # 4. Pointwise Stiffness Error (%)
    axes[1, 1].fill_between(x_eval, 0, ei_pct_err, color="tab:red", alpha=0.25)
    axes[1, 1].plot(x_eval, ei_pct_err, color="tab:red", lw=1.8, label="|EI_pred - EI_true| / EI0")
    axes[1, 1].axvline(xc_true, color="blue", ls=":", alpha=0.6, label=f"True Crack ({xc_true:.2f})")
    axes[1, 1].set_title("Normalized Stiffness Error (% of EI0)")
    axes[1, 1].set_xlabel("Normalized Position (x / L)")
    axes[1, 1].set_ylabel("Error (% of EI0)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f"Structural Health Monitoring Results — Sample ID {sid}", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"shm_inverse_id{sid}.png")
    plt.savefig(out_path, dpi=180)
    print(f"Saved evaluation plot to {out_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_id", type=int, default=0, help="Sample ID from dataset_samples.csv")
    parser.add_argument("--epochs", type=int, default=4000, help="Final AdamW epochs after multi-start")
    parser.add_argument("--print_every", type=int, default=200, help="Log every N epochs (use 1 for every epoch)")
    args = parser.parse_args()

    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    meta = pd.read_csv("data/dataset_samples.csv")
    sensors_df = pd.read_csv("data/dataset_sensors.csv")

    row = meta[meta["id"] == args.sample_id].iloc[0]
    L, q, EI0 = float(row["L"]), float(row["q"]), float(row["EI0"])

    s_df = sensors_df[sensors_df["id"] == args.sample_id].sort_values("x_rel")
    x_s = torch.tensor(s_df["x_rel"].values, dtype=torch.float32, device=device).view(-1, 1)
    w_s = torch.tensor(s_df["w_noisy"].values, dtype=torch.float32, device=device).view(-1, 1)

    w_scale = float(w_s.abs().max().item())
    x_col = torch.linspace(0.0, 1.0, 150, device=device).view(-1, 1)
    x_bc = torch.tensor([[0.0], [1.0]], dtype=torch.float32, device=device, requires_grad=True)

    # --- Stage 1: Multi-start search for initial crack position ---
    candidates = [0.20, 0.35, 0.50, 0.65, 0.80]
    best_loss = float("inf")
    best_state = None
    best_xc_init = None
    multistar_results = []

    print(f"Training Inverse PINN on Sample ID={args.sample_id} | L={L:.2f}, q={q:.2f}, EI0={EI0:.2f} | Device={device}")
    print("\n--- Stage 1: Multi-start crack location search ---")

    for xc0 in candidates:
        torch.manual_seed(42)
        cand_model = InverseBeamPINN(EI0=EI0, w_scale=w_scale, init_xc=xc0).to(device)
        opt = torch.optim.AdamW(cand_model.parameters(), lr=3e-3)

        for _ in range(400):
            opt.zero_grad()
            loss, _, _, _ = compute_loss(cand_model, x_s, w_s, x_col, x_bc, L, q, w_scale)
            loss.backward()
            opt.step()

        final_loss = loss.item()
        xc_est, depth_est, _ = [v.item() for v in cand_model.get_crack_params()]
        multistar_results.append({"init_xc": xc0, "loss": final_loss, "xc": xc_est, "depth": depth_est})
        print(f"  init_xc={xc0:.2f} -> loss={final_loss:.3e} | xc={xc_est:.3f} | depth={depth_est:.3f}")

        if final_loss < best_loss:
            best_loss = final_loss
            best_state = copy.deepcopy(cand_model.state_dict())
            best_xc_init = xc0

    print(f"Selected best start: init_xc={best_xc_init:.2f} (loss={best_loss:.3e})\n")

    # --- Stage 2: Full training from best candidate ---
    model = InverseBeamPINN(EI0=EI0, w_scale=w_scale, init_xc=best_xc_init).to(device)
    model.load_state_dict(best_state)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {total_params:,} (2,209 w_net + 3 crack params)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"epoch": [], "total": [], "data": [], "pde": [], "bc": [], "xc": [], "depth": [], "sigma": []}

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        loss, loss_data, loss_pde, loss_bc = compute_loss(
            model, x_s, w_s, x_col, x_bc, L, q, w_scale
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Record metrics every 10 epochs for smooth curves
        if epoch % 10 == 0 or epoch == 1:
            xc_now, depth_now, sigma_now = [v.item() for v in model.get_crack_params()]
            history["epoch"].append(epoch)
            history["total"].append(loss.item())
            history["data"].append(loss_data.item())
            history["pde"].append(loss_pde.item())
            history["bc"].append(loss_bc.item())
            history["xc"].append(xc_now)
            history["depth"].append(depth_now)
            history["sigma"].append(sigma_now)

        if epoch % args.print_every == 0 or epoch == 1:
            xc_now, depth_now, _ = [v.item() for v in model.get_crack_params()]
            print(
                f"Epoch {epoch:4d} | total={loss.item():.3e} | data={loss_data.item():.3e} | "
                f"pde={loss_pde.item():.3e} | xc={xc_now:.3f} | depth={depth_now:.3f}"
            )

    print("Polishing with L-BFGS...")
    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=400, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs.zero_grad()
        loss, _, _, _ = compute_loss(
            model, x_s, w_s, x_col, x_bc, L, q, w_scale
        )
        loss.backward()
        return loss

    lbfgs.step(closure)

    # Save weights & prediction CSV into outputs/
    model_path = os.path.join(out_dir, f"inverse_pinn_id{args.sample_id}.pt")
    torch.save(model.state_dict(), model_path)

    model.eval()
    x_eval = torch.linspace(0.0, 1.0, 200, device=device).view(-1, 1)
    pde_res_eval, _ = beam_pde_residual(model, x_eval.clone(), L, q)
    pde_res_np = (pde_res_eval / q).detach().cpu().numpy().flatten()

    with torch.no_grad():
        w_eval = model.forward_w(x_eval).cpu().numpy().flatten()
        ei_eval = model.forward_ei(x_eval).cpu().numpy().flatten()
        x_eval_np = x_eval.cpu().numpy().flatten()

    pred_df = pd.DataFrame({"x_rel": x_eval_np, "w_pred": w_eval, "EI_pred": ei_eval})
    pred_path = os.path.join(out_dir, f"pinn_pred_id{args.sample_id}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved {pred_path} and {model_path}")

    save_training_diagnostics(args.sample_id, row, history, multistar_results, x_eval_np, pde_res_np, out_dir)
    save_evaluation_plots(args.sample_id, row, s_df, pred_df, out_dir)


if __name__ == "__main__":
    main()