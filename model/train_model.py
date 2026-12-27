import os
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
    def __init__(self, EI0, w_scale):
        super().__init__()
        self.EI0 = EI0
        self.w_scale = w_scale
        self.w_net = MLP([1, 32, 32, 32, 1])

        # Learnable Gaussian crack parameters:
        # center xc in (0, 1), depth d in (0, 0.8), width sigma > 0
        self.raw_xc = nn.Parameter(torch.tensor(0.0))      # sigmoid(0) = 0.5
        self.raw_depth = nn.Parameter(torch.tensor(-1.0))  # ~0.27 initial dip
        self.raw_sigma = nn.Parameter(torch.tensor(-3.0))  # narrow crack width

    def forward_w(self, x_rel):
        return self.w_net(x_rel) * self.w_scale

    def forward_ei(self, x_rel):
        xc = torch.sigmoid(self.raw_xc)
        depth = 0.80 * torch.sigmoid(self.raw_depth)
        sigma = 0.02 + 0.10 * torch.sigmoid(self.raw_sigma)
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


def save_plots(sid, row, s_df, pred_df):
    truth = pd.read_csv("data/dataset_truth.csv")
    t_df = truth[truth["id"] == sid].sort_values("x_rel")

    w_true_interp = np.interp(pred_df["x_rel"], t_df["x_rel"], t_df["w"])
    ei_true_interp = np.interp(pred_df["x_rel"], t_df["x_rel"], t_df["EI_true"])

    w_rel_l2 = np.linalg.norm(pred_df["w_pred"] - w_true_interp) / np.linalg.norm(w_true_interp) * 100
    ei_rel_l2 = np.linalg.norm(pred_df["EI_pred"] - ei_true_interp) / np.linalg.norm(ei_true_interp) * 100

    xc_true = float(row["x_crack_rel"])
    xc_pred = float(pred_df.loc[pred_df["EI_pred"].idxmin(), "x_rel"])
    loc_err_pct = abs(xc_pred - xc_true) * 100

    print("\n=== Evaluation Summary ===")
    print(f"Crack Location (x/L): True = {xc_true:.3f} | Pred = {xc_pred:.3f} | Err = {loc_err_pct:.2f}%")
    print(f"Deflection Rel L2:    {w_rel_l2:.3f}%")
    print(f"Stiffness  Rel L2:    {ei_rel_l2:.3f}%")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)

    axes[0].plot(t_df["x_rel"], t_df["w"], "k-", lw=2, label="True C++ FEM")
    axes[0].plot(pred_df["x_rel"], pred_df["w_pred"], "--", color="tab:orange", lw=2, label="Inverse PINN")
    axes[0].scatter(s_df["x_rel"], s_df["w_noisy"], c="red", s=40, zorder=5, label="Noisy Sensors")
    axes[0].set_title(f"Deflection w(x) — Sample {sid} (L2 Err: {w_rel_l2:.2f}%)")
    axes[0].set_xlabel("Normalized Position (x / L)")
    axes[0].set_ylabel("Deflection w")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_df["x_rel"], t_df["EI_true"], "b-", lw=2, label="True EI(x)")
    axes[1].plot(pred_df["x_rel"], pred_df["EI_pred"], "--", color="tab:orange", lw=2, label="PINN Reconstructed EI(x)")
    axes[1].axvline(xc_true, color="blue", ls=":", alpha=0.6, label=f"True Crack ({xc_true:.2f})")
    axes[1].axvline(xc_pred, color="tab:orange", ls=":", alpha=0.8, label=f"Pred Crack ({xc_pred:.2f})")
    axes[1].set_title(f"Stiffness EI(x) — Loc Err: {loc_err_pct:.2f}% | EI L2: {ei_rel_l2:.2f}%")
    axes[1].set_xlabel("Normalized Position (x / L)")
    axes[1].set_ylabel("Flexural Rigidity EI(x)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = f"outputs/shm_inverse_id{sid}.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved plot to {out_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_id", type=int, default=0, help="Sample ID from dataset_samples.csv")
    parser.add_argument("--epochs", type=int, default=5000, help="AdamW epochs")
    parser.add_argument("--print_every", type=int, default=100, help="Log every N epochs (use 1 for every epoch)")
    args = parser.parse_args()

    meta = pd.read_csv("data/dataset_samples.csv")
    sensors_df = pd.read_csv("data/dataset_sensors.csv")

    row = meta[meta["id"] == args.sample_id].iloc[0]
    L, q, EI0 = float(row["L"]), float(row["q"]), float(row["EI0"])

    s_df = sensors_df[sensors_df["id"] == args.sample_id].sort_values("x_rel")
    x_s = torch.tensor(s_df["x_rel"].values, dtype=torch.float32, device=device).view(-1, 1)
    w_s = torch.tensor(s_df["w_noisy"].values, dtype=torch.float32, device=device).view(-1, 1)

    w_scale = float(w_s.abs().max().item())
    model = InverseBeamPINN(EI0=EI0, w_scale=w_scale).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Training Inverse PINN on Sample ID={args.sample_id} | L={L:.2f}, q={q:.2f}, EI0={EI0:.2f} | Device={device}")
    print(f"Total Trainable Parameters: {total_params:,} (2,209 w_net + 3 crack params)")

    x_col = torch.linspace(0.0, 1.0, 150, device=device).view(-1, 1)
    x_bc = torch.tensor([[0.0], [1.0]], dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        loss, loss_data, loss_pde, loss_bc = compute_loss(
            model, x_s, w_s, x_col, x_bc, L, q, w_scale
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % args.print_every == 0 or epoch == 1:
            xc_now = torch.sigmoid(model.raw_xc).item()
            depth_now = (0.80 * torch.sigmoid(model.raw_depth)).item()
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

    os.makedirs("outputs", exist_ok=True)
    torch.save(model.state_dict(), f"outputs/inverse_pinn_id{args.sample_id}.pt")

    model.eval()
    with torch.no_grad():
        x_eval = torch.linspace(0.0, 1.0, 200, device=device).view(-1, 1)
        w_eval = model.forward_w(x_eval).cpu().numpy().flatten()
        ei_eval = model.forward_ei(x_eval).cpu().numpy().flatten()
        x_eval_np = x_eval.cpu().numpy().flatten()

    pred_df = pd.DataFrame({"x_rel": x_eval_np, "w_pred": w_eval, "EI_pred": ei_eval})
    pred_path = f"data/pinn_pred_id{args.sample_id}.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved {pred_path} and outputs/inverse_pinn_id{args.sample_id}.pt")

    save_plots(args.sample_id, row, s_df, pred_df)


if __name__ == "__main__":
    main()