# reaction_baseline.py — Top-k RBA + Resampling version (drop-in replacement for the original file)
import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import LBFGS
from tqdm import tqdm
from util import *
from model_dict import get_model

# -------------------------
# Numerical and randomness settings
# -------------------------
# torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = False

seed = 0
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

step_size = 1e-4
num_step = 5

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument('--model', type=str, default='KAN')
parser.add_argument('--device', type=str, default='cuda:0')
args = parser.parse_args()
device = args.device

# -------------------------
# Top-k RBA (with resampling) implementation
# -------------------------
class TopK_RBA(nn.Module):
    """
        Stabilized Top-k reinforced pointwise weighting:
            - Normalize |r| using the 95th percentile (q95)
            - Apply a strong boost to only the top-k% samples while keeping a mild boost for the rest
            - Memory term rsum: rsum <- gamma*rsum + eta*[(1-alpha)*mask + alpha] * s_norm
            - Weight w = base + boost*mask*rsum, clipped to [w_min, w_max]
    """
    def __init__(self, n_total: int, k_frac: float = 0.3, eta: float = 1e-3, gamma: float = 0.999,
                 base_weight: float = 1.0, boost: float = 4.0, alpha_non_top: float = 0.2,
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
    # Memory accumulation
        inc = self.eta * ((1.0 - self.alpha_non_top) * mask + self.alpha_non_top) * s_norm
        self.rsum.mul_(self.gamma).add_(inc)
        self.rsum.clamp_(min=0.0, max=1e3)
    # Weight computation
        w = self.base_weight + self.boost * mask * self.rsum
        w = torch.clamp(w, min=self.w_min, max=self.w_max)
        return w.detach()

    @torch.no_grad()
    def reset_with_keep(self, keep_rsum: torch.Tensor, n_total: int):
        new_rsum = torch.zeros((n_total, 1), dtype=self.rsum.dtype, device=self.rsum.device)
        k = keep_rsum.shape[0]
        if k > 0:
            new_rsum[:k] = keep_rsum
        self.rsum.copy_(new_rsum)

def compute_residual_reaction(model, x: torch.Tensor, t: torch.Tensor,
                              k: float = 5.0, create_graph: bool = True):
    """
    Residual of the reaction equation: r = u_t - k * u * (1 - u)
    create_graph=True: used for training; False: used for weighting/proxy evaluation (two forward passes for stability)
    """
    if create_graph:
        u = model(x, t)
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                                  retain_graph=True, create_graph=True)[0]
        r = u_t - k * u * (1.0 - u)
        return r, u
    else:
    # First forward pass: compute u_t
        x1 = x.detach().clone().requires_grad_(True)
        t1 = t.detach().clone().requires_grad_(True)
        u1 = model(x1, t1)
        u_t = torch.autograd.grad(u1, t1, grad_outputs=torch.ones_like(u1),
                                  retain_graph=False, create_graph=False)[0]
    # Second forward pass: compute u
        x2 = x.detach().clone().requires_grad_(False)
        t2 = t.detach().clone().requires_grad_(False)
        u2 = model(x2, t2)
        r = u_t - k * u2 * (1.0 - u2)
        return r.detach(), u2.detach()

def proxy_grid_points(x_range, t_range, nx: int, nt: int):
    x = np.linspace(x_range[0], x_range[1], nx, dtype=np.float32)
    t = np.linspace(t_range[0], t_range[1], nt, dtype=np.float32)
    X, T = np.meshgrid(x, t, indexing="ij")
    return np.stack([X.reshape(-1), T.reshape(-1)], axis=1).astype(np.float32)

def compute_abs_residual_on_points(model, X: np.ndarray, k=5.0,
                                   device='cpu', batch: int = 8192) -> np.ndarray:
    """Evaluate |r| on any point set X(N,2) in batches with create_graph=False."""
    N = X.shape[0]
    out = np.empty((N,), dtype=np.float32)
    s = 0
    while s < N:
        e = min(s + batch, N)
        xt = torch.tensor(X[s:e, 0:1], dtype=torch.float32, device=device, requires_grad=True)
        tt = torch.tensor(X[s:e, 1:2], dtype=torch.float32, device=device, requires_grad=True)
        r, _ = compute_residual_reaction(model, xt, tt, k=k, create_graph=False)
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
    k: float,
    x_range, t_range,
    keep_frac: float = 0.5,
    alpha_uniform: float = 0.3,
    beta: float = 1.0,
    proxy_nx: int = 129, proxy_nt: int = 129, proxy_batch: int = 4096,
    device='cpu', keep_by_topk: bool = True
):
    """
        Hybrid resampling:
            - Retain keep_frac of the current points (keep top-|r| or random if keep_by_topk=False)
            - Sample n_resid new points from the proxy grid with p ∝ (|r| + eps)^beta
            - Sample n_uni points from a uniform distribution
            - Return the new set X_new(N,2) and keep_rsum(K,1)
    """
    N = X_curr.shape[0]
    n_keep = int(keep_frac * N)
    n_rest = N - n_keep
    n_uni = int(alpha_uniform * n_rest)
    n_resid = n_rest - n_uni

    # Select points to keep
    if n_keep > 0:
        if keep_by_topk:
            abs_r_curr = compute_abs_residual_on_points(model, X_curr, k=k, device=device, batch=proxy_batch)
            idx = np.argpartition(-abs_r_curr, n_keep - 1)[:n_keep]
            keep_idx = np.sort(idx)
        else:
            keep_idx = np.sort(np.random.choice(N, size=n_keep, replace=False))
        X_keep = X_curr[keep_idx]
        rsum_keep = rba.rsum.detach().cpu().numpy()[keep_idx]
    else:
        X_keep = np.empty((0, 2), dtype=np.float32)
        rsum_keep = np.empty((0, 1), dtype=np.float32)

    # Residual-guided sampling on the proxy grid
    X_proxy = proxy_grid_points(x_range, t_range, proxy_nx, proxy_nt)
    scores = compute_abs_residual_on_points(model, X_proxy, k=k, device=device, batch=proxy_batch)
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

    # Uniform sampling to fill the remainder
    X_uni = uniform_in_box(n_uni, x_range, t_range) if n_uni > 0 else np.empty((0, 2), dtype=np.float32)

    # Assemble the new dataset
    X_new = np.vstack([X_keep, X_resid, X_uni]).astype(np.float32)
    keep_rsum = torch.as_tensor(rsum_keep, dtype=torch.float32, device=rba.rsum.device)
    return X_new, keep_rsum

# -------------------------
# Hyperparameters and data
# -------------------------
# RBA / resampling toggles
ENABLE_RBA = True 
ENABLE_RESAMPLE = True
K_REACT = 5.0  # Reaction coefficient k

# Top-k RBA schedule (cosine annealing)
RBA_K_FRAC_INIT = 0.7
RBA_K_FRAC_FINAL = 0.1
RBA_TOTAL_STEPS = 1000
RBA_ETA = 1e-3
RBA_GAMMA = 0.995
RBA_BASE = 1.0
RBA_BOOST = 4.0
RBA_ALPHA_NON_TOP = 0.5
RBA_W_CLIP = (1.0, 10.0)

# Resampling settings
RESAMPLE_EVERY = 100
KEEP_FRAC = 0.5
ALPHA_UNIFORM = 0.3
BETA_PWR = 1.0
PROXY_NX = 129
PROXY_NT = 129
PROXY_BATCH = 4096
X_RANGE = (0.0, 2.0 * np.pi)
T_RANGE = (0.0, 1.0)

# Sampling points and boundary/initial data (aligned with the original reaction script)
res, b_left, b_right, b_upper, b_lower = get_data([0, 2 * np.pi], [0, 1], 101, 101)
res_test, _, _, _, _ = get_data([0, 2 * np.pi], [0, 1], 101, 101)

if args.model == 'PINNsFormer' or args.model == 'PINNMamba':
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

# Model selection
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

optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe',
              tolerance_grad=1e-8, tolerance_change=1e-10)
print(model)
print(get_n_params(model))

# Enable RBA / resampling only for non-sequence shapes (consistent with the original implementation)
if x_res.dim() != 2:
    ENABLE_RBA = False
    ENABLE_RESAMPLE = False

N_r = x_res.shape[0]
if ENABLE_RBA:
    rba = TopK_RBA(n_total=N_r, k_frac=RBA_K_FRAC_INIT, eta=RBA_ETA, gamma=RBA_GAMMA,
                   base_weight=RBA_BASE, boost=RBA_BOOST, alpha_non_top=RBA_ALPHA_NON_TOP,
                   w_clip=RBA_W_CLIP, device=x_res.device)
w_fixed = torch.ones((N_r, 1), dtype=torch.float32, device=x_res.device)

loss_track = []

def get_cosine_annealed_k_frac(step: int, total_steps: int = RBA_TOTAL_STEPS) -> float:
    ratio = min(step / total_steps, 1.0)
    cos_decay = 0.5 * (1.0 + np.cos(np.pi * ratio))
    k_frac = RBA_K_FRAC_FINAL + (RBA_K_FRAC_INIT - RBA_K_FRAC_FINAL) * cos_decay
    return float(k_frac)

# Training
print(f"\n{'='*70}")
print(f"RBA Top-k Fraction Cosine Annealing Schedule:")
print(f"  Initial: {RBA_K_FRAC_INIT:.3f} → Final: {RBA_K_FRAC_FINAL:.3f}")
print(f"  Step   0: {RBA_K_FRAC_INIT:.3f} | 250: {get_cosine_annealed_k_frac(250):.3f} | "
      f"500: {get_cosine_annealed_k_frac(500):.3f} | 750: {get_cosine_annealed_k_frac(750):.3f} | "
      f"1000: {RBA_K_FRAC_FINAL:.3f}")
print(f"{'='*70}\n")

for i in tqdm(range(1000)):
    # 1) Dynamically update k_frac
    if ENABLE_RBA:
        rba.k_frac = get_cosine_annealed_k_frac(i)
        if (i + 1) % 100 == 0 and len(loss_track) > 0:
            print(f"[Step {i+1:4d}] k_frac={rba.k_frac:.3f}  last_loss={sum(loss_track[-1]):.3e}  "
                  f"w∈[{w_fixed.min().item():.2f},{w_fixed.max().item():.2f}]  "
                  f"rsum∈[{rba.rsum.min().item():.2f},{rba.rsum.max().item():.2f}]")

    # 2) Before each outer iteration, update w_fixed using the stable residual evaluation
    if ENABLE_RBA:
        r_eval, _ = compute_residual_reaction(model, x_res, t_res, k=K_REACT, create_graph=False)
        w_fixed = rba.update(r_eval)

    def closure():
        pred_res = model(x_res, t_res)
        pred_left = model(x_left, t_left)
        pred_right = model(x_right, t_right)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)

        u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
                                  retain_graph=True, create_graph=True)[0]

    # Reaction equation residual r = u_t - k*u*(1-u)
        r = u_t - K_REACT * pred_res * (1.0 - pred_res)
        loss_res = torch.mean((w_fixed * r) ** 2) if ENABLE_RBA else torch.mean(r ** 2)

    # Periodic boundary plus initial condition (matches the original reaction script)
        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean(
            (pred_left[:, 0] - torch.exp(- (x_left[:, 0] - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))) ** 2)

        loss_track.append([loss_res.item(), loss_bc.item(), loss_ic.item()])
        loss = loss_res + 10 * loss_bc + loss_ic

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    # 3) Resample while keeping the total number of collocation points constant
    if ENABLE_RESAMPLE and ((i + 1) % RESAMPLE_EVERY == 0):
        X_curr = np.hstack([x_res.detach().cpu().numpy(), t_res.detach().cpu().numpy()]).astype(np.float32)
        X_new, keep_rsum = resample_collocation(
            X_curr, model, rba, k=K_REACT,
            x_range=X_RANGE, t_range=T_RANGE,
            keep_frac=KEEP_FRAC, alpha_uniform=ALPHA_UNIFORM, beta=BETA_PWR,
            proxy_nx=PROXY_NX, proxy_nt=PROXY_NT, proxy_batch=PROXY_BATCH,
            device=x_res.device, keep_by_topk=True
        )
    # Replace collocation tensors
        x_res = torch.tensor(X_new[:, 0:1], dtype=torch.float32, requires_grad=True, device=device)
        t_res = torch.tensor(X_new[:, 1:2], dtype=torch.float32, requires_grad=True, device=device)
    # Retain accumulated memory
        rba.reset_with_keep(keep_rsum, n_total=N_r)
        if ENABLE_RBA and (i + 1) % 100 == 0:
            print(f"    ✓ Resampled at step {i+1}: kept {len(keep_rsum)}/{N_r} points with memory")

print(f"\n{'='*70}")
print('Train Loss: {:4f}'.format(np.sum(loss_track[-1])))

# -------------------------
# Save checkpoint
# -------------------------
if not os.path.exists('./results/'):
    os.makedirs('./results/')
torch.save(model.state_dict(), f'./results/1dreaction_{args.model}_{num_step}_{step_size}_rba_topk.pt')

# -------------------------
# Testing and visualization
# -------------------------
if args.model == 'PINNsFormer' or args.model == 'PINNMamba':
    res_test = make_time_sequence(res_test, num_step=5, step=1e-4)

res_test = torch.tensor(res_test, dtype=torch.float32, requires_grad=True).to(device)
x_test, t_test = res_test[:, ..., 0:1], res_test[:, ..., 1:2]

with torch.no_grad():
    pred = model(x_test, t_test)[:, 0:1].cpu().numpy()
pred = pred.reshape(101, 101)

def h(x):
    return np.exp(- (x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))

def u_ana(x, t):
    return h(x) * np.exp(K_REACT * t) / (h(x) * np.exp(K_REACT * t) + 1 - h(x))

res_test_np, _, _, _, _ = get_data([0, 2 * np.pi], [0, 1], 101, 101)
u = u_ana(res_test_np[:, 0], res_test_np[:, 1]).reshape(101, 101)

rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))

# Optional: save the k_frac annealing curve
if ENABLE_RBA:
    steps = np.arange(0, 1000)
    k_fracs = [get_cosine_annealed_k_frac(s) for s in steps]
    plt.figure(figsize=(8, 4))
    plt.plot(steps, k_fracs, linewidth=2.0)
    plt.axhline(y=RBA_K_FRAC_INIT, linestyle='--', linewidth=1.0, alpha=0.7)
    plt.axhline(y=RBA_K_FRAC_FINAL, linestyle='--', linewidth=1.0, alpha=0.7)
    plt.xlabel('Training Step'); plt.ylabel('Top-k Fraction (k_frac)')
    plt.title('RBA Top-k Fraction Cosine Annealing Schedule')
    plt.tight_layout()
    plt.savefig('./results/k_frac_cosine_schedule_reaction.pdf', bbox_inches='tight', dpi=150)

# Visualize predictions, ground truth, and error
plt.figure(figsize=(4, 3))
plt.imshow(pred, extent=[0, 2*np.pi, 1, 0], aspect='auto')
plt.xlabel('x'); plt.ylabel('t'); plt.title('Predicted u(x,t)')
plt.colorbar(); plt.tight_layout()
plt.savefig(f'./results/1d_reaction_{args.model}_{num_step}_{step_size}_pred_rba2_topk.pdf', bbox_inches='tight')

# Additional SVG version
plt.savefig(f'./results/1d_reaction_{args.model}_{num_step}_{step_size}_pred_rba2_topk.svg',
            bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, 2*np.pi, 1, 0], aspect='auto')
plt.xlabel('x'); plt.ylabel('t'); plt.title('Exact u(x,t)')
plt.colorbar(); plt.tight_layout()
plt.savefig('./results/1d_reaction_exact.pdf', bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(pred - u, extent=[0, 2*np.pi, 1, 0], aspect='auto', cmap='coolwarm', vmin=-0.15, vmax=0.15)
plt.xlabel('x'); plt.ylabel('t'); plt.title('Absolute Error')
plt.colorbar(); plt.tight_layout()
plt.savefig(f'./results/1d_reaction_{args.model}_{num_step}_{step_size}_error_rba2_topk.pdf', bbox_inches='tight')
