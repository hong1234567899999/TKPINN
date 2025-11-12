# wave_baseline_rba2.py
# Top-k RBA + Resampling for 1D wave equation (u_tt = c^2 u_xx)
# Stable implementation aligned with the structure and approach of convection_baseline_rba2.py

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
from torch.optim import LBFGS, Adam
from tqdm import tqdm
import os
import argparse
import numpy as np
from util import *
from model_dict import get_model

#torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = False

# =========================
# Top-k RBA + Resampling
# =========================
class TopK_RBA(nn.Module):
    """
        Stabilized Top-k reinforced pointwise weighting:
            - q95 normalization over |r|
            - Apply a strong boost only to the top-k% samples while keeping a mild boost for the rest to avoid over-localization
            - Memory term rsum: rsum <- gamma*rsum + eta*[(1-alpha)*mask + alpha]*s_norm
            - Weight definition: w = base + boost*mask*rsum, clipped to [w_min, w_max]
    """
    def __init__(self, n_total: int, k_frac: float = 0.3, eta: float = 1e-3, gamma: float = 0.999,
                 base_weight: float = 1.0, boost: float = 5.0, alpha_non_top: float = 0.2,
                 w_clip=(1.0, 10.0), device=None, dtype=torch.float32):
        super().__init__()
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.k_frac = float(k_frac)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.base_weight = float(base_weight)
        self.boost = float(boost)
        self.alpha_non_top = float(alpha_non_top)
        self.w_min, self.w_max = w_clip
        self.register_buffer('rsum', torch.zeros((n_total, 1), dtype=dtype, device=device))

    @torch.no_grad()
    def update(self, residual: torch.Tensor) -> torch.Tensor:
        # residual: (N,1)
        s = residual.detach().abs().flatten()
        # Robust scale estimate
        M = torch.quantile(s, 0.95) if s.numel() > 1 else s.max()
        M = torch.clamp(M, min=1e-12)
        s_norm = (s / M).view(-1, 1)
        # Top-k mask
        if self.k_frac <= 0.0:
            mask = torch.zeros_like(s_norm)
        elif self.k_frac >= 1.0:
            mask = torch.ones_like(s_norm)
        else:
            tau = torch.quantile(s, 1.0 - self.k_frac)
            mask = (s.view(-1, 1) >= tau).to(s_norm.dtype)
        # Memory update
        inc = self.eta * ((1.0 - self.alpha_non_top) * mask + self.alpha_non_top) * s_norm
        self.rsum.mul_(self.gamma).add_(inc)
        self.rsum.clamp_(min=0.0, max=1e3)
        # Weight clipping
        w = self.base_weight + self.boost * mask * self.rsum
        w = torch.clamp(w, min=self.w_min, max=self.w_max)
        return w.detach()

    @torch.no_grad()
    def reset_with_keep(self, keep_rsum: torch.Tensor, n_total: int):
        """
        Reset rsum after resampling: keep the memory for retained samples and zero out new ones.
            - keep_rsum: (K,1) memory of retained samples (first K entries in the new set)
            - n_total: new total number of samples
        """
        new_rsum = torch.zeros((n_total, 1), dtype=self.rsum.dtype, device=self.rsum.device)
        k = keep_rsum.shape[0]
        if k > 0:
            new_rsum[:k] = keep_rsum
        self.rsum.copy_(new_rsum)

def compute_residual_wave(model, x: torch.Tensor, t: torch.Tensor, c: float = 2.0, create_graph: bool = True):
    """
    Residual of the 1D wave equation: r = u_tt - c^2 * u_xx
    create_graph=True: used for training (second-order gradients on the same graph)
    create_graph=False: stable evaluation (two independent forward passes for u_xx and u_tt)
    """
    if create_graph:
        u = model(x, t)
        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        r = u_tt - (c ** 2) * u_xx
        return r, u
    else:
        # Compute u_xx independently
        x1 = x.detach().clone().requires_grad_(True)
        t1 = t.detach().clone().requires_grad_(True)
        u1 = model(x1, t1)
        u_x = torch.autograd.grad(u1, x1, grad_outputs=torch.ones_like(u1), retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x1, grad_outputs=torch.ones_like(u1), retain_graph=False, create_graph=False)[0]
        # Compute u_tt independently
        x2 = x.detach().clone().requires_grad_(True)
        t2 = t.detach().clone().requires_grad_(True)
        u2 = model(x2, t2)
        u_t = torch.autograd.grad(u2, t2, grad_outputs=torch.ones_like(u2), retain_graph=True, create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t2, grad_outputs=torch.ones_like(u2), retain_graph=False, create_graph=False)[0]
        r = u_tt - (c ** 2) * u_xx
        return r.detach(), u2.detach()

def proxy_grid_points(x_range, t_range, nx: int, nt: int):
    x = np.linspace(x_range[0], x_range[1], nx, dtype=np.float32)
    t = np.linspace(t_range[0], t_range[1], nt, dtype=np.float32)
    X, T = np.meshgrid(x, t, indexing="ij")
    return np.stack([X.reshape(-1), T.reshape(-1)], axis=1).astype(np.float32)

def compute_abs_residual_on_points(model, X: np.ndarray, c=2.0, device='cpu', batch: int = 8192) -> np.ndarray:
    """
    Evaluate |r| over a point set X(N,2) in batches with create_graph=False using two stable forward passes.
    """
    N = X.shape[0]
    out = np.empty((N,), dtype=np.float32)
    s = 0
    while s < N:
        e = min(s + batch, N)
        xt = torch.tensor(X[s:e, 0:1], dtype=torch.float32, device=device, requires_grad=True)
        tt = torch.tensor(X[s:e, 1:2], dtype=torch.float32, device=device, requires_grad=True)
        r, _ = compute_residual_wave(model, xt, tt, c=c, create_graph=False)
        out[s:e] = r.abs().detach().cpu().numpy().reshape(-1)
        s = e
    return out

def uniform_in_box(n: int, x_range, t_range):
    X = np.random.uniform(x_range[0], x_range[1], size=(n, 1)).astype(np.float32)
    T = np.random.uniform(t_range[0], t_range[1], size=(n, 1)).astype(np.float32)
    return np.hstack([X, T]).astype(np.float32)

def resample_collocation(
    X_curr: np.ndarray,             # (N,2)
    model,
    rba: TopK_RBA,
    c: float,
    x_range, t_range,
    keep_frac: float = 0.5,
    alpha_uniform: float = 0.3,
    beta: float = 1.0,
    proxy_nx: int = 129, proxy_nt: int = 129, proxy_batch: int = 4096,
    device='cpu', keep_by_topk: bool = True
):
    """
        Hybrid resampling:
            - Retain keep_frac of the current points (top-|r| or random)
            - Sample n_resid points from the proxy grid with p ∝ (|r| + eps)^beta
            - Uniformly sample n_uni points
    """
    N = X_curr.shape[0]
    n_keep = int(keep_frac * N)
    n_rest = N - n_keep
    n_uni = int(alpha_uniform * n_rest)
    n_resid = n_rest - n_uni

    # Select points to keep
    if n_keep > 0:
        if keep_by_topk:
            abs_r_curr = compute_abs_residual_on_points(model, X_curr, c=c, device=device, batch=proxy_batch)
            idx = np.argpartition(-abs_r_curr, n_keep - 1)[:n_keep]
            keep_idx = np.sort(idx)
        else:
            keep_idx = np.sort(np.random.choice(N, size=n_keep, replace=False))
        X_keep = X_curr[keep_idx]
        rsum_keep = rba.rsum.detach().cpu().numpy()[keep_idx]
    else:
        X_keep = np.empty((0, 2), dtype=np.float32)
        rsum_keep = np.empty((0, 1), dtype=np.float32)

    # Proxy-grid sampling
    X_proxy = proxy_grid_points(x_range, t_range, proxy_nx, proxy_nt)
    scores = compute_abs_residual_on_points(model, X_proxy, c=c, device=device, batch=proxy_batch)
    p = np.power(scores + 1e-12, beta)
    ps = p.sum()
    if ps <= 0.0 or not np.isfinite(ps):
        p = np.full_like(p, 1.0 / max(len(p), 1))
    else:
        p = p / ps
    if n_resid > 0:
        replace = n_resid > X_proxy.shape[0]
        idx_resid = np.random.choice(X_proxy.shape[0], size=n_resid, replace=replace, p=p)
        X_resid = X_proxy[idx_resid]
    else:
        X_resid = np.empty((0, 2), dtype=np.float32)

    # Uniform sampling
    X_uni = uniform_in_box(n_uni, x_range, t_range) if n_uni > 0 else np.empty((0, 2), dtype=np.float32)

    # Assemble the combined set
    X_new = np.vstack([X_keep, X_resid, X_uni]).astype(np.float32)
    keep_rsum = torch.as_tensor(rsum_keep, dtype=torch.float32, device=rba.rsum.device)
    return X_new, keep_rsum

# =========================
# Experiment configuration and random seeds
# =========================
seed = 1
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
step_size = 1e-4
num_step = 5

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument('--model', type=str, default='PINN')
parser.add_argument('--device', type=str, default='cuda:0')
args = parser.parse_args()
device = args.device

# RBA / Resample hyperparameters
ENABLE_RBA = True # Ensure this stays True, otherwise RBA/Resample won't activate
ENABLE_RESAMPLE = True # Ensure this stays True
C_WAVE = 2.0  # u_tt = (C_WAVE^2) u_xx, with IC/exact solution matching cos(2*pi*t) and cos(6*pi*t)

# Top-k RBA cosine annealing
RBA_K_FRAC_INIT = 0.7
RBA_K_FRAC_FINAL = 0.1
RBA_TOTAL_STEPS = 1000

RBA_ETA = 1e-3
RBA_GAMMA = 0.999
RBA_BASE = 1
RBA_BOOST = 4.0
RBA_ALPHA_NON_TOP = 0.4
RBA_W_CLIP = (1.0, 10.0)

# Resampling (keep the number of samples constant)
RESAMPLE_EVERY = 50
KEEP_FRAC = 0.5
ALPHA_UNIFORM = 0.3
BETA_PWR = 1.0
PROXY_NX = 129
PROXY_NT = 129
PROXY_BATCH = 4096
X_RANGE = (0.0, 1.0)
T_RANGE = (0.0, 1.0)

# =========================
# Data and model
# =========================
res, b_left, b_right, b_upper, b_lower = get_data([0, 1], [0, 1], 101, 101)
res_test, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)

# Build time-sequence inputs for certain models (consistent with the original version)
if args.model == 'PINNsFormer' or args.model == 'PINNsFormer_Enc_Only':
    res = make_time_sequence(res, num_step=num_step, step=step_size)
    b_left = make_time_sequence(b_left, num_step=num_step, step=step_size)
    b_right = make_time_sequence(b_right, num_step=num_step, step=step_size)
    b_upper = make_time_sequence(b_upper, num_step=num_step, step=step_size)
    b_lower = make_time_sequence(b_lower, num_step=num_step, step=step_size)

res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(device)
b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(device)
b_right = torch.tensor(b_right, dtype=torch.float32, requires_grad=True).to(device)
b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(device)
b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(device)

x_res, t_res = res[:, ..., 0:1], res[:, ..., 1:2]
x_left, t_left = b_left[:, ..., 0:1], b_left[:, ..., 1:2]
x_right, t_right = b_right[:, ..., 0:1], b_right[:, ..., 1:2]
x_upper, t_upper = b_upper[:, ..., 0:1], b_upper[:, ..., 1:2]
x_lower, t_lower = b_lower[:, ..., 0:1], b_lower[:, ..., 1:2]

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

if args.model == 'KAN':
    model = get_model(args).Model(width=[2, 5, 5, 1], grid=5, k=3, grid_eps=1.0,
                                  noise_scale_base=0.25, device=device).to(device)
elif args.model == 'QRes':
    model = get_model(args).Model(in_dim=2, hidden_dim=256, out_dim=1, num_layer=4).to(device)
    model.apply(init_weights)
elif args.model == 'PINNsFormer' or args.model == 'PINNsFormer_Enc_Only':
    model = get_model(args).Model(in_dim=2, hidden_dim=32, out_dim=1, num_layer=1).to(device)
    model.apply(init_weights)
else:
    model = get_model(args).Model(in_dim=2, hidden_dim=512, out_dim=1, num_layer=4).to(device)
    model.apply(init_weights)

# Optimizer: aligned with the convection baseline
optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe', tolerance_grad=1e-8, tolerance_change=1e-10)
print(model)
print(get_n_params(model))

# ============ RBA initialization ============
# For PINNsFormer/PINNMamba, x_res may not be 2D, so adjust ENABLE_RBA / ENABLE_RESAMPLE accordingly
if x_res.dim() != 2:
    ENABLE_RBA = False
    ENABLE_RESAMPLE = False

N_r = x_res.shape[0]
if ENABLE_RBA:
    rba = TopK_RBA(
        n_total=N_r, k_frac=RBA_K_FRAC_INIT, eta=RBA_ETA, gamma=RBA_GAMMA,
        base_weight=RBA_BASE, boost=RBA_BOOST, alpha_non_top=RBA_ALPHA_NON_TOP,
        w_clip=RBA_W_CLIP, device=x_res.device
    )
w_fixed = torch.ones((N_r, 1), dtype=torch.float32, device=x_res.device)

loss_track = []
pi = torch.tensor(np.pi, dtype=torch.float32, requires_grad=False).to(device)

# =========================
# Cosine-annealed k_frac scheduler
# =========================
def get_cosine_annealed_k_frac(step: int, total_steps: int = RBA_TOTAL_STEPS) -> float:
    ratio = min(step / total_steps, 1.0)
    cos_decay = 0.5 * (1.0 + np.cos(np.pi * ratio))
    k_frac = RBA_K_FRAC_FINAL + (RBA_K_FRAC_INIT - RBA_K_FRAC_FINAL) * cos_decay
    return float(k_frac)

# =========================
# Training
# =========================
print(f"\n{'='*70}")
print(f"RBA Top-k Fraction Cosine Annealing Schedule:")
print(f"  Initial: {RBA_K_FRAC_INIT:.3f} → Final: {RBA_K_FRAC_FINAL:.3f}")
print(f"  Key Milestones:")
print(f"    Step   0: k_frac = {RBA_K_FRAC_INIT:.3f}")
print(f"    Step 250: k_frac = {get_cosine_annealed_k_frac(250):.3f}")
print(f"    Step 500: k_frac = {get_cosine_annealed_k_frac(500):.3f}")
print(f"    Step 750: k_frac = {get_cosine_annealed_k_frac(750):.3f}")
print(f"    Step 1000: k_frac = {RBA_K_FRAC_FINAL:.3f}")
print(f"{'='*70}\n")

for i in tqdm(range(1000)):
    # 1) Update k_frac via cosine annealing
    if ENABLE_RBA:
        current_k_frac = get_cosine_annealed_k_frac(i)
        rba.k_frac = current_k_frac
        if (i + 1) % 100 == 0:
            w_min, w_max = w_fixed.min().item(), w_fixed.max().item()
            rsum_min, rsum_max = rba.rsum.min().item(), rba.rsum.max().item()
            loss_str = f"loss={np.sum(loss_track[-1]):.3e}" if loss_track else "loss=N/A"
            print(f"\n[Step {i+1:4d}] k_frac={current_k_frac:.3f} | "
                  f"w∈[{w_min:.2f},{w_max:.2f}] | rsum∈[{rsum_min:.2f},{rsum_max:.2f}] | {loss_str}")

    # 2) Update pointwise weights once per outer iteration
    if ENABLE_RBA:
        r_eval, _ = compute_residual_wave(model, x_res, t_res, c=C_WAVE, create_graph=False)
        w_fixed = rba.update(r_eval)

    def closure():
        pred_res = model(x_res, t_res)
        pred_left = model(x_left, t_left)
        pred_right = model(x_right, t_right)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)

        # PDE residual: u_tt - c^2 u_xx
        u_x = torch.autograd.grad(pred_res, x_res, grad_outputs=torch.ones_like(pred_res),
                                  retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(pred_res),
                                   retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
                                  retain_graph=True, create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t_res, grad_outputs=torch.ones_like(pred_res),
                                   retain_graph=True, create_graph=True)[0]
        r = u_tt - (C_WAVE ** 2) * u_xx
        loss_res = torch.mean((w_fixed * r) ** 2) if ENABLE_RBA else torch.mean(r ** 2)

        # Boundary conditions: u(0,t)=0, u(1,t)=0
        loss_bc = torch.mean((pred_upper) ** 2) + torch.mean((pred_lower) ** 2)

        # Initial conditions: u(x,0)=sin(pi x)+0.5 sin(3 pi x), u_t(x,0)=0
        ui_t = torch.autograd.grad(pred_left, t_left, grad_outputs=torch.ones_like(pred_left),
                                   retain_graph=True, create_graph=True)[0]
        loss_ic_1 = torch.mean(
            (pred_left[:, 0] - torch.sin(pi * x_left[:, 0]) - 0.5 * torch.sin(3 * pi * x_left[:, 0])) ** 2
        )
        loss_ic_2 = torch.mean(ui_t ** 2)
        loss_ic = loss_ic_1 + loss_ic_2

        loss_track.append([loss_res.item(), loss_ic.item(), loss_bc.item()])
        loss = loss_res + loss_ic + loss_bc

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    # 3) Resample while keeping the number of collocation points unchanged
    if ENABLE_RESAMPLE and ((i + 1) % RESAMPLE_EVERY == 0):
        X_curr = np.hstack([x_res.detach().cpu().numpy(), t_res.detach().cpu().numpy()]).astype(np.float32)
        X_new, keep_rsum = resample_collocation(
            X_curr, model, rba, c=C_WAVE, x_range=X_RANGE, t_range=T_RANGE,
            keep_frac=KEEP_FRAC, alpha_uniform=ALPHA_UNIFORM, beta=BETA_PWR,
            proxy_nx=PROXY_NX, proxy_nt=PROXY_NT, proxy_batch=PROXY_BATCH,
            device=x_res.device, keep_by_topk=True
        )
        # Replace collocation tensors
        x_res = torch.tensor(X_new[:, 0:1], dtype=torch.float32, requires_grad=True, device=device)
        t_res = torch.tensor(X_new[:, 1:2], dtype=torch.float32, requires_grad=True, device=device)
        # Retain memory
        rba.reset_with_keep(keep_rsum, n_total=N_r)

        if ENABLE_RBA and (i + 1) % 100 == 0:
            print(f"    ✓ Resampled at step {i+1}: kept {len(keep_rsum)}/{N_r} points with memory")

print(f"\n{'='*70}")
print('Train Loss: {:4f}'.format(np.sum(loss_track[-1])))

# =========================
# Save model
# =========================
os.makedirs('./results/wave/', exist_ok=True)
torch.save(model.state_dict(), f'./results/wave/1dwave_{args.model}_{num_step}_{step_size}_rba2.pt')

# =========================
# Testing and visualization
# =========================
# Test grid (matches the training baseline)
if args.model == 'PINNsFormer' or args.model == 'PINNsFormer_Enc_Only':
    res_test = make_time_sequence(res_test, num_step=num_step, step=step_size)

res_test = torch.tensor(res_test, dtype=torch.float32, requires_grad=True).to(device)
x_test, t_test = res_test[:, ..., 0:1], res_test[:, ..., 1:2]

with torch.no_grad():
    pred = model(x_test, t_test)[:, 0:1]
pred = pred.cpu().numpy().reshape(101, 101)

# Exact solution (matching IC and c=2)
def u_ana(x, t):
    return np.sin(np.pi * x) * np.cos(2 * np.pi * t) + 0.5 * np.sin(3 * np.pi * x) * np.cos(6 * np.pi * t)

res_test_np, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)
u = u_ana(res_test_np[:, 0], res_test_np[:, 1]).reshape(101, 101)

rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))

# k_frac schedule (dashed lines here are grid lines; keep or adjust as needed)
if ENABLE_RBA:
    steps = np.arange(0, 1000)
    k_fracs = [get_cosine_annealed_k_frac(s) for s in steps]
    plt.figure(figsize=(8, 4))
    plt.plot(steps, k_fracs, linewidth=2.5, color='#2E86AB', label='Cosine Annealing')
    # The axhline calls draw horizontal reference lines; remove them if not needed
    plt.axhline(y=RBA_K_FRAC_INIT, color='#06A77D', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Initial = {RBA_K_FRAC_INIT}')
    plt.axhline(y=RBA_K_FRAC_FINAL, color='#D62828', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Final = {RBA_K_FRAC_FINAL}')
    plt.xlabel('Training Step', fontsize=12)
    plt.ylabel('Top-k Fraction (k_frac)', fontsize=12)
    plt.title('RBA Top-k Fraction Cosine Annealing Schedule', fontsize=13, fontweight='bold')
    plt.legend(fontsize=10, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle=':', linewidth=0.8) # Grid for the curve plot to aid reading trends
    plt.xlim(0, 1000)
    plt.ylim(0, RBA_K_FRAC_INIT * 1.05) # Adjust the upper bound to avoid clipping
    plt.tight_layout()
    plt.savefig('./results/wave/k_frac_cosine_schedule.pdf', bbox_inches='tight', dpi=150)
    print("✅ k_frac schedule saved to ./results/wave/k_frac_cosine_schedule.pdf")

# Prediction plot (grid removed)
plt.figure(figsize=(4, 3))
plt.imshow(pred, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Predicted u(x,t)')
plt.colorbar()
plt.gca().grid(False) # Explicitly disable the grid on the current Axes
plt.tight_layout()
plt.savefig(f'./results/wave/1dwave_{args.model}_{num_step}_{step_size}_pred_rba2.pdf', bbox_inches='tight')

# Exact solution plot (grid removed)
plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Exact u(x,t)')
plt.colorbar()
plt.gca().grid(False) # Explicitly disable the grid on the current Axes
plt.tight_layout()
plt.savefig('./results/wave/1dwave_exact.pdf', bbox_inches='tight')

# Error plot (grid removed)
plt.figure(figsize=(4, 3))
plt.imshow(pred - u, extent=[0, 1, 1, 0], aspect='auto', cmap='coolwarm', vmin=-0.3, vmax=0.3)
plt.xlabel('x')
plt.ylabel('t')
plt.title('Absolute Error')
plt.colorbar()
plt.gca().grid(False) # Explicitly disable the grid on the current Axes
plt.tight_layout()
plt.savefig(f'./results/wave/1dwave_{args.model}_{num_step}_{step_size}_error_rba2.pdf', bbox_inches='tight')

