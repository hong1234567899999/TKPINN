# reaction_kfrac_ablation.py
# 运行 4 组 RBA_K_FRAC_INIT（0.7/0.6/0.5/0.4），对比 Loss(平滑) 与 rMSE 曲线（单图多线）。
import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from torch.optim import LBFGS
from tqdm import tqdm
from util import *
from model_dict import get_model

# -------------------------
# 基本设置
# -------------------------
# torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = False

def set_seed(seed=0):
    np.random.seed(seed); random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)

def moving_average(y, window=21):
    window = int(max(3, window))
    if window % 2 == 0:
        window += 1
    if len(y) < window:
        return np.asarray(y, dtype=float)
    kernel = np.ones(window) / window
    pad = window // 2
    ypad = np.pad(np.asarray(y, dtype=float), (pad, pad), mode='edge')
    return np.convolve(ypad, kernel, mode='valid')

# -------------------------
# Top-k RBA（与再采样）实现
# -------------------------
class TopK_RBA(nn.Module):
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
        s = residual.detach().abs().flatten()
        M = torch.quantile(s, 0.95) if s.numel() > 1 else s.max()
        M = torch.clamp(M, min=1e-12)
        s_norm = (s / M).view(-1, 1)
        if self.k_frac <= 0.0:
            mask = torch.zeros_like(s_norm)
        elif self.k_frac >= 1.0:
            mask = torch.ones_like(s_norm)
        else:
            tau = torch.quantile(s, 1.0 - self.k_frac)
            mask = (s.view(-1, 1) >= tau).to(s_norm.dtype)
        inc = self.eta * ((1.0 - self.alpha_non_top) * mask + self.alpha_non_top) * s_norm
        self.rsum.mul_(self.gamma).add_(inc)
        self.rsum.clamp_(min=0.0, max=1e3)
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
    if create_graph:
        u = model(x, t)
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                                  retain_graph=True, create_graph=True)[0]
        r = u_t - k * u * (1.0 - u)
        return r, u
    else:
        x1 = x.detach().clone().requires_grad_(True)
        t1 = t.detach().clone().requires_grad_(True)
        u1 = model(x1, t1)
        u_t = torch.autograd.grad(u1, t1, grad_outputs=torch.ones_like(u1),
                                  retain_graph=False, create_graph=False)[0]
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
    X_curr: np.ndarray, model, rba: TopK_RBA, k: float,
    x_range, t_range, keep_frac: float = 0.5, alpha_uniform: float = 0.3, beta: float = 1.0,
    proxy_nx: int = 129, proxy_nt: int = 129, proxy_batch: int = 4096,
    device='cpu', keep_by_topk: bool = True
):
    N = X_curr.shape[0]
    n_keep = int(keep_frac * N)
    n_rest = N - n_keep
    n_uni = int(alpha_uniform * n_rest)
    n_resid = n_rest - n_uni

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
    X_uni = uniform_in_box(n_uni, x_range, t_range) if n_uni > 0 else np.empty((0, 2), dtype=np.float32)

    X_new = np.vstack([X_keep, X_resid, X_uni]).astype(np.float32)
    keep_rsum = torch.as_tensor(rsum_keep, dtype=torch.float32, device=rba.rsum.device)
    return X_new, keep_rsum

# -------------------------
# 单次实验（给定 RBA_K_FRAC_INIT）
# -------------------------
def run_single_experiment(args, init_k_frac=0.7):
    # 固定随机种子，保证对比公平
    set_seed(0)

    step_size = 1e-4
    num_step = 5

    # RBA/再采样控制
    ENABLE_RBA = True
    ENABLE_RESAMPLE = True
    K_REACT = 5.0

    # 其余 RBA/采样超参与您的脚本一致
    RBA_K_FRAC_INIT = float(init_k_frac)
    RBA_K_FRAC_FINAL = 0.1
    RBA_TOTAL_STEPS = 1000
    RBA_ETA = 1e-3
    RBA_GAMMA = 0.995
    RBA_BASE = 1.0
    RBA_BOOST = 4.0
    RBA_ALPHA_NON_TOP = 0.5
    RBA_W_CLIP = (1.0, 10.0)

    RESAMPLE_EVERY = 100
    KEEP_FRAC = 0.5
    ALPHA_UNIFORM = 0.3
    BETA_PWR = 1.0
    PROXY_NX = 129
    PROXY_NT = 129
    PROXY_BATCH = 4096
    X_RANGE = (0.0, 2.0*np.pi)
    T_RANGE = (0.0, 1.0)

    # 数据
    res, b_left, b_right, b_upper, b_lower = get_data([0, 2*np.pi], [0, 1], 101, 101)
    res_test, _, _, _, _ = get_data([0, 2*np.pi], [0, 1], 101, 101)

    # 评估网格 & 真解（用于 rMSE）
    def h_np(x):
        return np.exp(- (x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
    def u_ana_np(x, t):
        h = h_np(x)
        return h * np.exp(K_REACT * t) / (h * np.exp(K_REACT * t) + 1 - h)

    if args.model in ('PINNsFormer', 'PINNMamba'):
        res_eval_np = make_time_sequence(res_test, num_step=5, step=1e-4)
    else:
        res_eval_np = res_test
    u_exact_eval = u_ana_np(res_eval_np[:, 0], res_eval_np[:, 1]).astype(np.float32)
    u_exact_norm = np.sqrt(np.mean(u_exact_eval**2) + 1e-12)

    def eval_relative_rmse(model):
        with torch.no_grad():
            grid = torch.tensor(res_eval_np, dtype=torch.float32, device=args.device, requires_grad=False)
            xg, tg = grid[:, 0:1], grid[:, 1:2]
            pred = model(xg, tg)[:, 0:1].cpu().numpy().reshape(-1)
        rmse = np.sqrt(np.mean((pred - u_exact_eval.reshape(-1))**2)) / u_exact_norm
        return float(rmse)

    # （可选）时间序列训练输入
    if args.model in ('PINNsFormer', 'PINNMamba'):
        res = make_time_sequence(res, num_step=num_step, step=step_size)
        b_left = make_time_sequence(b_left, num_step=num_step, step=step_size)
        b_right = make_time_sequence(b_right, num_step=num_step, step=step_size)
        b_upper = make_time_sequence(b_upper, num_step=num_step, step=step_size)
        b_lower = make_time_sequence(b_lower, num_step=num_step, step=step_size)

    device = args.device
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

    # 模型
    if args.model == 'KAN':
        model = get_model(args).Model(width=[2, 5, 5, 1], grid=5, k=3, grid_eps=1.0,
                                      noise_scale_base=0.25, device=device).to(device)
    elif args.model == 'QRes':
        model = get_model(args).Model(in_dim=2, hidden_dim=256, out_dim=1, num_layer=4).to(device)
        model.apply(init_weights)
    elif args.model in ('PINNsFormer', 'PINNsFormer_Enc_Only'):
        model = get_model(args).Model(in_dim=2, hidden_dim=32, out_dim=1, num_layer=1).to(device)
        model.apply(init_weights)
    else:
        model = get_model(args).Model(in_dim=2, hidden_dim=512, out_dim=1, num_layer=4).to(device)
        model.apply(init_weights)

    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe',
                  tolerance_grad=1e-8, tolerance_change=1e-10)

    # 非序列形状下才启用 RBA/再采样（保持与原实现一致）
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
    loss_total_hist = []
    rmse_hist, rmse_step_hist = [], []
    RMSE_EVERY = 10

    def get_cosine_annealed_k_frac(step: int, total_steps: int = RBA_TOTAL_STEPS) -> float:
        ratio = min(step / total_steps, 1.0)
        cos_decay = 0.5 * (1.0 + np.cos(np.pi * ratio))
        return float(RBA_K_FRAC_FINAL + (RBA_K_FRAC_INIT - RBA_K_FRAC_FINAL) * cos_decay)

    for i in tqdm(range(1000), desc=f"init_k={RBA_K_FRAC_INIT:.1f}"):
        if ENABLE_RBA:
            rba.k_frac = get_cosine_annealed_k_frac(i)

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
            r = u_t - K_REACT * pred_res * (1.0 - pred_res)
            loss_res = torch.mean((w_fixed * r) ** 2) if ENABLE_RBA else torch.mean(r ** 2)

            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_ic = torch.mean(
                (pred_left[:, 0] - torch.exp(- (x_left[:, 0] - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))) ** 2)

            loss_track.append([loss_res.item(), loss_bc.item(), loss_ic.item()])
            loss = loss_res + 10 * loss_bc + loss_ic

            optim.zero_grad()
            loss.backward()
            return loss

        optim.step(closure)

        loss_total_hist.append(sum(loss_track[-1]))

        if ENABLE_RESAMPLE and ((i + 1) % RESAMPLE_EVERY == 0):
            X_curr = np.hstack([x_res.detach().cpu().numpy(), t_res.detach().cpu().numpy()]).astype(np.float32)
            X_new, keep_rsum = resample_collocation(
                X_curr, model, rba, k=K_REACT,
                x_range=X_RANGE, t_range=T_RANGE,
                keep_frac=KEEP_FRAC, alpha_uniform=ALPHA_UNIFORM, beta=BETA_PWR,
                proxy_nx=PROXY_NX, proxy_nt=PROXY_NT, proxy_batch=PROXY_BATCH,
                device=x_res.device, keep_by_topk=True
            )
            x_res = torch.tensor(X_new[:, 0:1], dtype=torch.float32, requires_grad=True, device=device)
            t_res = torch.tensor(X_new[:, 1:2], dtype=torch.float32, requires_grad=True, device=device)
            rba.reset_with_keep(keep_rsum, n_total=N_r)

        if (i % RMSE_EVERY == 0) or (i == 999):
            rmse_hist.append(eval_relative_rmse(model)); rmse_step_hist.append(i)

    return np.array(loss_total_hist, dtype=float), np.array(rmse_step_hist, dtype=int), np.array(rmse_hist, dtype=float)

# -------------------------
# 主函数：跑四组并绘图
# -------------------------
def main():
    parser = argparse.ArgumentParser('RBA k_frac ablation')
    parser.add_argument('--model', type=str, default='PINN')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    args.device = args.device

    os.makedirs('./results/ablation_kfrac/', exist_ok=True)
    

    k_list = [ 0.4, 0.3, 0.2 ]
    loss_curves = {}
    rmse_curves = {}

    for k in k_list:
        loss_hist, rmse_steps, rmse_hist = run_single_experiment(args, init_k_frac=k)
        loss_curves[k] = loss_hist
        rmse_curves[k] = (rmse_steps, rmse_hist)

        # 也可保存原始曲线，便于复现实验
        np.save(f'./results/ablation_kfrac/loss_hist_k{k:.1f}.npy', loss_hist)
        np.save(f'./results/ablation_kfrac/rmse_steps_k{k:.1f}.npy', rmse_steps)
        np.save(f'./results/ablation_kfrac/rmse_hist_k{k:.1f}.npy', rmse_hist)

    # 统一绘图风格（论文风格）
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "lines.linewidth": 2.2,
    })

    # -------- Loss（仅平滑曲线，无 raw、无曲线批注） --------
    fig1, ax1 = plt.subplots(figsize=(6.0, 3.8))
    colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']
    for color, k in zip(colors, k_list):
        y = loss_curves[k]
        win = max(11, len(y)//50)
        ys = moving_average(y, window=win)
        xs = np.linspace(0, len(y)-1, len(ys))
        ax1.plot(xs, ys, color=color, label=f'k0.{int(k*10)}')
    ax1.set_yscale('log')
    ax1.set_xlabel('Training iteration')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss (smoothed)')
    ax1.legend(frameon=False, ncol=2)
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    fig1.tight_layout()
    fig1.savefig('./results/ablation_kfrac/reaction_loss_kfrac_compare.pdf', bbox_inches='tight')
    plt.close(fig1)

    # -------- rMSE（按评估步，默认 raw 曲线） --------
    fig2, ax2 = plt.subplots(figsize=(6.0, 3.8))
    for color, k in zip(colors, k_list):
        steps, vals = rmse_curves[k]
        ax2.plot(steps, vals, color=color, label=f'k0.{int(k*10)}')
    ax2.set_xlabel('Training iteration')
    ax2.set_ylabel('rMSE')
    ax2.set_title('Relative RMSE')
    ax2.legend(frameon=False, ncol=2)
    fig2.tight_layout()
    fig2.savefig('./results/ablation_kfrac/reaction_rmse_kfrac_compare.pdf', bbox_inches='tight')
    plt.close(fig2)

    print('✅ Saved: ./results/ablation_kfrac/reaction_loss_kfrac_compare.pdf')
    print('✅ Saved: ./results/ablation_kfrac/reaction_rmse_kfrac_compare.pdf')

if __name__ == "__main__":
    main()
