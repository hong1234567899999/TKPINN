import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
from torch.optim import LBFGS,Adam
from tqdm import tqdm
import os
import argparse
import numpy as np
from util import *
from model_dict import get_model

#torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = False

# =========================
# Top-k RBA + Resampling 实现（稳定版，无NaN检测打印）
# =========================
class TopK_RBA(nn.Module):
    """
    Top-k 强化的逐点RBA权重:
      - 用 q95 归一化 |r|
      - 仅对 top-k% 的点施加强增益，其余点弱增益（防止过度局部）
      - 记忆 rsum: rsum <- gamma*rsum + eta*[(1-alpha)*mask + alpha] * s_norm
      - 权重 w = base + boost*mask*rsum, 并裁剪到 [w_min, w_max]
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
        # 稳健尺度
        M = torch.quantile(s, 0.95) if s.numel() > 1 else s.max()
        M = torch.clamp(M, min=1e-12)
        s_norm = (s / M).view(-1, 1)
        # Top-k 掩码
        if self.k_frac <= 0.0:
            mask = torch.zeros_like(s_norm)
        elif self.k_frac >= 1.0:
            mask = torch.ones_like(s_norm)
        else:
            tau = torch.quantile(s, 1.0 - self.k_frac)
            mask = (s.view(-1, 1) >= tau).to(s_norm.dtype)
        # 记忆更新（in-place，保持buffer）
        inc = self.eta * ((1.0 - self.alpha_non_top) * mask + self.alpha_non_top) * s_norm
        self.rsum.mul_(self.gamma).add_(inc)
        self.rsum.clamp_(min=0.0, max=1e3)  # 防止极端值积累

        # 权重（乘法增益）+ 裁剪
        w = self.base_weight + self.boost * mask * self.rsum
        w = torch.clamp(w, min=self.w_min, max=self.w_max)
        return w.detach()

    @torch.no_grad()
    def reset_with_keep(self, keep_rsum: torch.Tensor, n_total: int):
        """
        再采样后重置 rsum:
          - keep_rsum: (K,1) 保留样本的记忆(按新顺序的前K个)
          - n_total: 新的总样本数
          - 新样本的 rsum 初始化为 0
        """
        new_rsum = torch.zeros((n_total, 1), dtype=self.rsum.dtype, device=self.rsum.device)
        k = keep_rsum.shape[0]
        if k > 0:
            new_rsum[:k] = keep_rsum
        # 原地更新 buffer
        self.rsum.copy_(new_rsum)

def compute_residual_convection(model, x: torch.Tensor, t: torch.Tensor, c: float = 50.0, create_graph: bool = True):
    """
    一维对流方程残差: r = u_t + c * u_x
    create_graph=True: 训练用；False: 权重/代理评估用（使用两次独立前向，避免对同一图多次grad引发不稳定）
    """
    if create_graph:
        u = model(x, t)
        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        r = u_t + c * u_x
        return r, u
    else:
        # 独立计算 u_x
        x1 = x.detach().clone().requires_grad_(True)
        t1 = t.detach().clone().requires_grad_(True)
        u1 = model(x1, t1)
        u_x = torch.autograd.grad(u1, x1, grad_outputs=torch.ones_like(u1), retain_graph=False, create_graph=False)[0]
        # 独立计算 u_t（新前向，避免在同一图上二次grad）
        x2 = x.detach().clone().requires_grad_(True)
        t2 = t.detach().clone().requires_grad_(True)
        u2 = model(x2, t2)
        u_t = torch.autograd.grad(u2, t2, grad_outputs=torch.ones_like(u2), retain_graph=False, create_graph=False)[0]
        r = u_t + c * u_x
        return r.detach(), u2.detach()

def proxy_grid_points(x_range, t_range, nx: int, nt: int):
    x = np.linspace(x_range[0], x_range[1], nx, dtype=np.float32)
    t = np.linspace(t_range[0], t_range[1], nt, dtype=np.float32)
    X, T = np.meshgrid(x, t, indexing="ij")
    return np.stack([X.reshape(-1), T.reshape(-1)], axis=1).astype(np.float32)

def compute_abs_residual_on_points(model, X: np.ndarray, c=50.0, device='cpu', batch: int = 8192) -> np.ndarray:
    """
    在任意点集 X(N,2) 上评估 |r|（分批，create_graph=False）
    使用两次独立前向的稳定残差计算（见 compute_residual_convection）
    """
    N = X.shape[0]
    out = np.empty((N,), dtype=np.float32)
    s = 0
    # 不在 no_grad 下，需追踪 x/t 的梯度，但不构图到参数（create_graph=False）
    while s < N:
        e = min(s + batch, N)
        xt = torch.tensor(X[s:e, 0:1], dtype=torch.float32, device=device, requires_grad=True)
        tt = torch.tensor(X[s:e, 1:2], dtype=torch.float32, device=device, requires_grad=True)
        r, _ = compute_residual_convection(model, xt, tt, c=c, create_graph=False)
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
    混合再采样：
      - 保留 keep_frac 的旧点（按当前 |r| 的 top 保留；若 keep_by_topk=False 则随机保留）
      - 从代理网格按 p∝(|r|+eps)^beta 采样 n_resid 个新点
      - 从均匀分布采样 n_uni 个新点
      - 返回新集合 X_new(N,2) 和 keep_rsum(K,1)
    """
    N = X_curr.shape[0]
    n_keep = int(keep_frac * N)
    n_rest = N - n_keep
    n_uni = int(alpha_uniform * n_rest)
    n_resid = n_rest - n_uni

    # keep indices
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

    # proxy sampling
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

    # uniform sampling
    X_uni = uniform_in_box(n_uni, x_range, t_range) if n_uni > 0 else np.empty((0, 2), dtype=np.float32)

    # assemble
    X_new = np.vstack([X_keep, X_resid, X_uni]).astype(np.float32)
    keep_rsum = torch.as_tensor(rsum_keep, dtype=torch.float32, device=rba.rsum.device)
    return X_new, keep_rsum

# =========================
# 实验配置与随机种子
# =========================
seed = 0
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
step_size = 1e-4
num_step=5

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument('--model', type=str, default='PINN')
parser.add_argument('--device', type=str, default='cuda:0')
args = parser.parse_args()
device = args.device

# RBA / RBS 开关与超参（默认开启，便于对比；保持与前面一致的规模与频率）
ENABLE_RBA = True
ENABLE_RESAMPLE = True
C_CONV = 50.0

# Top-k RBA - 余弦退火动态调整
RBA_K_FRAC_INIT = 0.7    # 初始值：广泛覆盖困难区域
RBA_K_FRAC_FINAL = 0.1     # 最终值：极度聚焦最困难点
RBA_TOTAL_STEPS = 1000     # 总训练步数

RBA_ETA = 1e-3
RBA_GAMMA = 0.999
RBA_BASE = 1.0
RBA_BOOST = 4.0
RBA_ALPHA_NON_TOP = 0.2
RBA_W_CLIP = (1.0, 10.0)

# Resampling（保持采点总数不变）
RESAMPLE_EVERY = 50
KEEP_FRAC = 0.5
ALPHA_UNIFORM = 0.3
BETA_PWR = 1.0
PROXY_NX = 129
PROXY_NT = 129
PROXY_BATCH = 4096
X_RANGE = (0.0, 2.0 * np.pi)
T_RANGE = (0.0, 1.0)

# ------- rMSE 曲线记录频率 -------
RMSE_EVERY = 10   # 每隔多少外层迭代评估一次 rMSE（权衡速度/精度）

# =========================
# 数据与模型
# =========================
res, b_left, b_right, b_upper, b_lower = get_data([0, 2 * np.pi], [0, 1], 101, 101)
res_test, b_left_test, _, _, _ = get_data([0, 2 * np.pi], [0, 1], 101, 101)

if args.model == 'PINNsFormer' or args.model == 'PINNMamba':
    res = make_time_sequence(res, num_step=num_step, step=step_size)
    b_left = make_time_sequence(b_left, num_step=num_step, step=step_size)
    b_right = make_time_sequence(b_right, num_step=num_step, step=step_size)
    b_upper = make_time_sequence(b_upper, num_step=num_step, step=step_size)
    b_lower = make_time_sequence(b_lower, num_step=num_step, step=step_size)

if args.model == 'PINNsFormer' or args.model == 'PINNMamba':
    res_test = make_time_sequence(res_test, num_step=num_step, step=step_size)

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

print(t_res)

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

# 优化器（保持你原设置）：1000 步 LBFGS 外层循环
optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe', tolerance_grad=1e-8, tolerance_change=1e-10)
print(model)
print(get_n_params(model))

# ============ RBA 初始化 ============
if x_res.dim() != 2:
    # 仅在非序列形状下启用（与你默认 PINN 一致）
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

# =========================
# 余弦退火 k_frac 调度函数
# =========================
def get_cosine_annealed_k_frac(step: int, total_steps: int = RBA_TOTAL_STEPS) -> float:
    """
    余弦退火调度: k_frac 从 RBA_K_FRAC_INIT 平滑衰减到 RBA_K_FRAC_FINAL
    
    公式: k(t) = k_final + 0.5 * (k_init - k_final) * (1 + cos(π * t / T))
    
    特点:
      - 前期快速下降（快速聚焦困难区域）
      - 中期平缓过渡（稳定训练主体）
      - 后期缓慢收敛（精细调整优化）
    
    Args:
        step: 当前训练步数 [0, total_steps)
        total_steps: 总训练步数
    
    Returns:
        当前的 k_frac 值
    """
    ratio = min(step / total_steps, 1.0)  # 归一化到 [0, 1]
    cos_decay = 0.5 * (1.0 + np.cos(np.pi * ratio))
    k_frac = RBA_K_FRAC_FINAL + (RBA_K_FRAC_INIT - RBA_K_FRAC_FINAL) * cos_decay
    return float(k_frac)

# =========================
# —— 新增：rMSE 评估准备 ——
# =========================
# 精确解：u(x,t)=sin(x-50 t)
def u_res(x, t):
    return np.sin(x - 50 * t)

# 用与测试可视化相同的 101x101 网格进行 rMSE 评估（避免分布漂移）
res_test_np, _, _, _, _ = get_data([0, 2 * np.pi], [0, 1], 101, 101)
u_exact_grid = u_res(res_test_np[:, 0], res_test_np[:, 1]).reshape(101, 101)
u_exact_norm = np.sqrt(np.mean(u_exact_grid ** 2) + 1e-12)

rmse_hist = []        # rMSE 值序列
rmse_step_hist = []   # 对应的外层迭代步

def eval_relative_rmse(model, device):
    with torch.no_grad():
        grid = torch.tensor(res_test_np, dtype=torch.float32, device=device)
        xg, tg = grid[:, 0:1], grid[:, 1:2]
        pred = model(xg, tg)[:, 0:1].cpu().numpy().reshape(101, 101)
    rmse = np.sqrt(np.mean((pred - u_exact_grid) ** 2)) / u_exact_norm
    return float(rmse)

# =========================
# 训练循环（1000步 LBFGS）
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
    # 1) 余弦退火动态更新 k_frac
    if ENABLE_RBA:
        current_k_frac = get_cosine_annealed_k_frac(i)
        rba.k_frac = current_k_frac  # 原地更新
        
        # 每 100 步打印诊断信息
        if (i + 1) % 100 == 0:
            w_min, w_max = w_fixed.min().item(), w_fixed.max().item()
            rsum_min, rsum_max = rba.rsum.min().item(), rba.rsum.max().item()
            loss_str = f"loss={loss_track[-1][0]:.3e}" if loss_track else "loss=N/A"
            print(f"\n[Step {i+1:4d}] k_frac={current_k_frac:.3f} | "
                  f"w∈[{w_min:.2f},{w_max:.2f}] | rsum∈[{rsum_min:.2f},{rsum_max:.2f}] | {loss_str}")
    
    # 2) 每个外层迭代更新一次逐点权重（固定给 closure 使用）
    if ENABLE_RBA:
        r_eval, _ = compute_residual_convection(model, x_res, t_res, c=C_CONV, create_graph=False)
        w_fixed = rba.update(r_eval)  # (N,1), detach

    def closure():
        pred_res = model(x_res, t_res)
        pred_left = model(x_left, t_left)
        pred_right = model(x_right, t_right)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)

        u_x = torch.autograd.grad(pred_res, x_res, grad_outputs=torch.ones_like(pred_res),
                                  retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
                                  retain_graph=True, create_graph=True)[0]

        r = u_t + C_CONV * u_x
        if ENABLE_RBA:
            loss_res = torch.mean((w_fixed * r) ** 2)
        else:
            loss_res = torch.mean(r ** 2)

        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean((pred_left[:, 0] - torch.sin(x_left[:, 0])) ** 2)

        loss_track.append([loss_res.item(), loss_bc.item(), loss_ic.item()])
        loss = loss_res + 10 * loss_bc + loss_ic

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    # —— 新增：按频率评估并记录 rMSE ——
    if (i % RMSE_EVERY == 0) or (i == 999):
        rmse_hist.append(eval_relative_rmse(model, device))
        rmse_step_hist.append(i)

    # 3) 再采样（保持采点总数不变）
    if ENABLE_RESAMPLE and ((i + 1) % RESAMPLE_EVERY == 0):
        X_curr = np.hstack([x_res.detach().cpu().numpy(), t_res.detach().cpu().numpy()]).astype(np.float32)
        X_new, keep_rsum = resample_collocation(
            X_curr, model, rba, c=C_CONV, x_range=X_RANGE, t_range=T_RANGE,
            keep_frac=KEEP_FRAC, alpha_uniform=ALPHA_UNIFORM, beta=BETA_PWR,
            proxy_nx=PROXY_NX, proxy_nt=PROXY_NT, proxy_batch=PROXY_BATCH,
            device=x_res.device, keep_by_topk=True
        )
        # 替换 collocation tensors
        x_res = torch.tensor(X_new[:, 0:1], dtype=torch.float32, requires_grad=True, device=device)
        t_res = torch.tensor(X_new[:, 1:2], dtype=torch.float32, requires_grad=True, device=device)
        # 保留已选样本的记忆
        rba.reset_with_keep(keep_rsum, n_total=N_r)
        
        # 再采样后打印信息
        if ENABLE_RBA and (i + 1) % 100 == 0:
            print(f"    ✓ Resampled at step {i+1}: kept {len(keep_rsum)}/{N_r} points with memory")

print(f"\n{'='*70}")
print('Train Loss: {:4f}'.format(np.sum(loss_track[-1])))

if not os.path.exists('./results/'):
    os.makedirs('./results/')

torch.save(model.state_dict(), f'./results/1dconvection_{args.model}_{num_step}_{step_size}.pt')

# =========================
# 可视化与误差评估（保持不变）
# =========================
res_test = torch.tensor(res_test, dtype=torch.float32, requires_grad=True).to(device)
x_test, t_test = res_test[:, ..., 0:1], res_test[:, ..., 1:2]
x_left_test, t_left_test = b_left_test[:, ..., 0:1], b_left_test[:, ..., 1:2]

pred = model(x_test, t_test)[:, 0:1]
u_x = torch.autograd.grad(pred, x_test, grad_outputs=torch.ones_like(pred), retain_graph=True,
                                  create_graph=True)[0]
u_t = torch.autograd.grad(pred, t_test, grad_outputs=torch.ones_like(pred), retain_graph=True,
                                  create_graph=True)[0]
pred = pred.cpu().detach().numpy()
pred = pred.reshape(101, 101)

def u_res(x, t):
    return np.sin(x - 50 * t)

res_test_np2, _, _, _, _ = get_data([0, 2 * np.pi], [0, 1], 101, 101)
u = u_res(res_test_np2[:, 0], res_test_np2[:, 1]).reshape(101, 101)

rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))

print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))

# =========================
# —— 新增：保存 rMSE 下降曲线 ——
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
})

fig_rmse, ax_rmse = plt.subplots(figsize=(5.3, 3.6))
ax_rmse.plot(rmse_step_hist, rmse_hist, lw=2.0)
ax_rmse.set_xlabel('Training iteration')
ax_rmse.set_ylabel('rMSE')
ax_rmse.set_title('Relative RMSE')
fig_rmse.tight_layout()
fig_rmse.savefig('./results/convection_rmse_curve.pdf', bbox_inches='tight')
plt.close(fig_rmse)
print("✅ rMSE curve saved to ./results/convection_rmse_curve.pdf")

# =========================
# 可视化 k_frac 余弦退火曲线
# =========================
if ENABLE_RBA:
    steps = np.arange(0, 1000)
    k_fracs = [get_cosine_annealed_k_frac(s) for s in steps]
    
    plt.figure(figsize=(8, 4))
    plt.plot(steps, k_fracs, linewidth=2.5, color='#2E86AB', label='Cosine Annealing')
    plt.axhline(y=RBA_K_FRAC_INIT, color='#06A77D', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Initial = {RBA_K_FRAC_INIT}')
    plt.axhline(y=RBA_K_FRAC_FINAL, color='#D62828', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Final = {RBA_K_FRAC_FINAL}')
    plt.xlabel('Training Step', fontsize=12)
    plt.ylabel('Top-k Fraction (k_frac)', fontsize=12)
    plt.title('RBA Top-k Fraction Cosine Annealing Schedule', fontsize=13, fontweight='bold')
    plt.legend(fontsize=10, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
    plt.xlim(0, 1000)
    plt.ylim(0, RBA_K_FRAC_INIT)
    plt.tight_layout()
    plt.savefig('./results/k_frac_cosine_schedule.pdf', bbox_inches='tight', dpi=150)
    print(f"✅ k_frac schedule saved to ./results/k_frac_cosine_schedule.pdf\n")

# =========================
# 可视化预测结果与误差
# =========================
plt.figure(figsize=(4, 3))
plt.imshow(pred, extent=[0, np.pi * 2, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Predicted u(x,t)')
plt.colorbar()
plt.tight_layout()
plt.savefig(f'./results/convection_{args.model}_{num_step}_{step_size}_pred_rba2.pdf', bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, np.pi * 2, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Exact u(x,t)')
plt.colorbar()
plt.tight_layout()
plt.savefig('./results/convection_exact.pdf', bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(pred - u, extent=[0, np.pi * 2, 1, 0], aspect='auto', cmap='coolwarm', vmin=-1, vmax=1)
plt.xlabel('x')
plt.ylabel('t')
plt.title('Absolute Error')
plt.colorbar()
plt.tight_layout()
plt.savefig(f'./results/convection_{args.model}_{num_step}_{step_size}_errorr_rba2.pdf', bbox_inches='tight')
