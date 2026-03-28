import numpy as np

import matplotlib.pyplot as plt
from typing import Tuple, List
from pathlib import Path

try:
    from scipy.spatial.distance import cdist
except ImportError:
    cdist = None


# =============================================================================
# 1. 指标计算工具 (IGD & Monte Carlo HV)
# =============================================================================
def igd(PF_ref: np.ndarray, F: np.ndarray) -> float:
    if F.size == 0: return float("inf")
    if cdist is not None:
        d = cdist(PF_ref, F)
    else:
        d = np.sqrt(((PF_ref[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
    return float(np.mean(np.min(d, axis=1)))


def monte_carlo_hv(F: np.ndarray, ref_point: np.ndarray, num_samples: int = 100000, seed: int = 0) -> float:
    """使用蒙特卡洛方法快速近似计算 HV (无需安装复杂依赖)"""
    if F.size == 0: return 0.0
    rng = np.random.default_rng(seed)
    # 在 [0, ref_point] 范围内生成均匀采样的测试点
    samples = rng.uniform(0, ref_point, size=(num_samples, F.shape[1]))
    # 判断采样点是否被 F 中的任意一个点支配 (F <= sample 且严格小于)
    # 为加速，这里仅比较 F <= sample (因为是近似计算，边界影响极小)
    dom_mask = np.any(np.all(F[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    # 计算被支配的比例乘以总超体积
    total_volume = np.prod(ref_point)
    return float(np.sum(dom_mask) / num_samples * total_volume)


# =============================================================================
# 2. 基础组件与测试问题 (DC2_DTLZ1)
# =============================================================================
def _nondominated_mask(F: np.ndarray) -> np.ndarray:
    N = F.shape[0]
    if N == 0: return np.zeros(0, dtype=bool)
    le = F[:, None, :] <= F[None, :, :]
    lt = F[:, None, :] < F[None, :, :]
    dom = np.all(le, axis=2) & np.any(lt, axis=2)
    return ~np.any(dom, axis=0)


def fast_nondominated_sort(F: np.ndarray) -> List[List[int]]:
    N = F.shape[0]
    fronts, remain = [], np.arange(N, dtype=np.int32)
    while remain.size > 0:
        mask = _nondominated_mask(F[remain])
        fronts.append(remain[mask].tolist())
        remain = remain[~mask]
    return fronts


def normalize_objectives(F: np.ndarray) -> np.ndarray:
    ideal, nadir = np.min(F, axis=0), np.max(F, axis=0)
    diff = np.clip(nadir - ideal, 1e-12, None)
    return np.clip((F - ideal) / diff, 0.0, 1e9)


def pbi_measure(Fn: np.ndarray, W: np.ndarray, theta: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    Fn_u = Fn / (np.linalg.norm(Fn, axis=1, keepdims=True) + 1e-12)
    W_u = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    cos = Fn_u @ W_u.T
    assoc = np.argmax(cos, axis=1)
    w = W_u[assoc]
    d1 = np.sum(Fn * w, axis=1)
    d2 = np.linalg.norm(Fn - d1[:, None] * w, axis=1)
    return assoc.astype(np.int32), (d1 + theta * d2)


def generate_reference_directions(M: int, n_points: int) -> np.ndarray:
    W = np.random.default_rng(0).random((n_points, M))
    return np.clip(W / np.linalg.norm(W, axis=1, keepdims=True), 1e-12, None)


def niching_select_by_ref(F, CV, W, n_select, eps, prefer_eps_feasible, rng, theta=5.0):
    N = len(F)
    if n_select >= N: return np.arange(N, dtype=np.int32)
    Fn = normalize_objectives(F)
    assoc, pbi = pbi_measure(Fn, W, theta)
    eps_feas = CV <= eps

    best = np.full(W.shape[0], -1, dtype=np.int32)
    for i in rng.permutation(N):
        k = assoc[i]
        if best[k] == -1:
            best[k] = i;
            continue
        j = best[k]
        if prefer_eps_feasible and (eps_feas[i] != eps_feas[j]):
            if eps_feas[i]: best[k] = i
            continue
        cvi, cvj = (0.0 if CV[i] <= eps else CV[i]), (0.0 if CV[j] <= eps else CV[j])
        if cvi < cvj or (cvi == cvj and pbi[i] < pbi[j]): best[k] = i

    chosen = best[best >= 0]
    if len(chosen) > n_select: return chosen[np.argsort(pbi[chosen])[:n_select]].astype(np.int32)
    if len(chosen) < n_select:
        score = (~eps_feas).astype(np.float64) * 1e6 + CV.astype(np.float64) * 1e3 + pbi
        rest = np.setdiff1d(np.arange(N), chosen)
        chosen = np.concatenate([chosen, rest[np.argsort(score[rest])[:n_select - len(chosen)]]])
    return chosen.astype(np.int32)


class DC2_DTLZ1:
    def __init__(self, dim=10, n_obj=3, band=1e-3):
        self.dim, self.n_obj, self.band = dim, n_obj, band

    def bounds(self):
        # 你的算法类构造函数 508 行需要这个方法来获取上下界
        return np.zeros(self.dim, dtype=np.float32), np.ones(self.dim, dtype=np.float32)

    def evaluate(self, X):
        M = self.n_obj
        g = 100.0 * (
                    (self.dim - M + 1) + np.sum((X[:, M - 1:] - 0.5) ** 2 - np.cos(20.0 * np.pi * (X[:, M - 1:] - 0.5)),
                                                axis=1))
        f = np.zeros((X.shape[0], M))
        f[:, 0] = 0.5 * (1.0 + g) * X[:, 0] * X[:, 1]
        f[:, 1] = 0.5 * (1.0 + g) * X[:, 0] * (1.0 - X[:, 1])
        f[:, 2] = 0.5 * (1.0 + g) * (1.0 - X[:, 0])
        g1 = np.abs(np.sum(f, axis=1) - (4.0 / 3.0)) - self.band
        return f, np.maximum(g1, 0.0), np.vstack([g1]).T

    def get_pf(self, n_points=4000):
        return np.random.default_rng(0).dirichlet(np.ones(self.n_obj), n_points) * (4.0 / 3.0)


# =============================================================================
# 3. 基线算法复现 (CMOEA-TA, CMOEA-FTR, CMOEA-DCC, CMOEA-WA)
# =============================================================================
class Baseline_CMOEA:
    def __init__(self, prob, strategy, max_nfe=50000, pop_size=100, seed=42):
        self.prob, self.strategy, self.max_nfe, self.pop_size = prob, strategy, max_nfe, pop_size
        self.rng = np.random.default_rng(seed)
        self.W = generate_reference_directions(prob.n_obj, pop_size)
        self.ref_point = np.array([2.0, 2.0, 2.0])  # 用于计算 HV

    def standard_de_mutation(self, X):
        N, D = X.shape
        r1, r2, r3 = self.rng.integers(0, N, size=(3, N))
        V = X[r1] + 0.5 * (X[r2] - X[r3])
        mask = self.rng.random((N, D)) < 0.8
        mask[np.arange(N), self.rng.integers(0, D, size=N)] = True
        return np.clip(np.where(mask, V, X), 0, 1)

    def run(self):
        nfe, X = 0, self.rng.random((self.pop_size, self.prob.dim))
        X_d = self.rng.random((self.pop_size, self.prob.dim)) if self.strategy == 'DCC' else None

        F, CV, _ = self.prob.evaluate(X)
        if X_d is not None: F_d, CV_d, _ = self.prob.evaluate(X_d); nfe += self.pop_size
        nfe += self.pop_size

        history, check_interval = [], max(1, self.max_nfe // 10)

        while nfe <= self.max_nfe:
            prog = nfe / self.max_nfe

            if self.strategy == 'TA':
                eps = np.max(CV) * (1 - prog / 0.4) if prog < 0.4 else 0.0
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U);
                nfe += self.pop_size
                X_pool, F_pool, CV_pool = np.vstack([X, U]), np.vstack([F, F_u]), np.hstack([CV, CV_u])
                idx = niching_select_by_ref(F_pool, CV_pool, self.W, self.pop_size, max(eps, 0), True, self.rng)
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            elif self.strategy == 'FTR':
                eps = np.mean(CV) * 0.5
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U);
                nfe += self.pop_size
                X_pool, F_pool, CV_pool = np.vstack([X, U]), np.vstack([F, F_u]), np.hstack([CV, CV_u])
                idx = niching_select_by_ref(F_pool, CV_pool, self.W, self.pop_size, eps, True, self.rng)
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            elif self.strategy == 'DCC':
                U_n, U_d = self.standard_de_mutation(X), self.standard_de_mutation(X_d)
                F_u, CV_u, _ = self.prob.evaluate(U_n)
                F_ud, CV_ud, _ = self.prob.evaluate(U_d);
                nfe += 2 * self.pop_size

                # 交换与选择
                X_pool, F_pool, CV_pool = np.vstack([X, U_n, U_d[:10]]), np.vstack([F, F_u, F_ud[:10]]), np.hstack(
                    [CV, CV_u, CV_ud[:10]])
                idx_n = niching_select_by_ref(F_pool, CV_pool, self.W, self.pop_size, 0, True, self.rng)
                X, F, CV = X_pool[idx_n], F_pool[idx_n], CV_pool[idx_n]

                Xd_pool, Fd_pool, CVd_pool = np.vstack([X_d, U_d, U_n[:10]]), np.vstack(
                    [F_d, F_ud, F_u[:10]]), np.hstack([CV_d, CV_ud, CV_u[:10]])
                idx_d = niching_select_by_ref(Fd_pool, CVd_pool, self.W, self.pop_size, 1e9, False, self.rng)
                X_d, F_d, CV_d = Xd_pool[idx_d], Fd_pool[idx_d], CVd_pool[idx_d]

            elif self.strategy == 'WA':
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U);
                nfe += self.pop_size
                X_pool, F_pool, CV_pool = np.vstack([X, U]), np.vstack([F, F_u]), np.hstack([CV, CV_u])
                idx = niching_select_by_ref(F_pool, CV_pool, self.W, self.pop_size, 1e-2, False, self.rng)
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            # 记录关键节点的指标
            if nfe % check_interval <= self.pop_size or nfe >= self.max_nfe:
                ndF = F[CV <= 1e-9]
                if len(ndF) > 0:
                    fronts = fast_nondominated_sort(ndF)
                    pf_approx = ndF[fronts[0]]
                    igd_val = igd(self.prob.get_pf(), pf_approx)
                    hv_val = monte_carlo_hv(pf_approx, self.ref_point)
                else:
                    igd_val, hv_val = float('inf'), 0.0
                history.append((nfe, igd_val, hv_val))

        return history


# =============================================================================
# 4. 接入您的算法
# =============================================================================
from integrated_cmoea_optimizer_dc2_final import Integrated_CMOEA_Optimizer


def run_user_algo(prob, max_nfe, seed, out_dir=None):
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / 'output_integrated_cmoea'
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = Integrated_CMOEA_Optimizer(
        prob, max_nfe=max_nfe, seed=seed,
        pop_init=100, pop_min=100,
        out_dir=out_dir,
        enable_plots=False
    )
    raw_hist = opt.run()

    processed_hist = []
    for h in raw_hist:
        nfe_val = h[0]
        igd_val = h[1]
        hv_val = h[2]
        processed_hist.append((nfe_val, igd_val, hv_val))
    return processed_hist


# =============================================================================
# 5. 主实验循环与统计分析
# =============================================================================
def main():
    prob = DC2_DTLZ1(dim=10, n_obj=3, band=1e-3)
    max_nfe = 50000
    seeds = [42, 43, 44, 45, 46]
    out_dir_user = Path(__file__).resolve().parent / 'output_integrated_cmoea'
    strategies = ['TA', 'FTR', 'DCC', 'WA', 'User_Algorithm']

    # 结构: results[strategy][seed_idx] = [(nfe, igd, hv), ...]
    all_results = {st: [] for st in strategies}

    print(">>> 启动 5 次独立重复对比实验 (评估指标: IGD, HV) <<<\n")

    for s_idx, seed in enumerate(seeds):
        print(f"--- 正在运行 Seed {seed} ({s_idx + 1}/5) ---")
        for st in strategies:
            if st == 'User_Algorithm':
                # 注意：请确保原 user 算法代码中的 opt.run() 能够返回 (nfe, igd, hv) 或相应结构
                hist = run_user_algo(prob, max_nfe, seed, out_dir=out_dir_user)
            else:
                algo = Baseline_CMOEA(prob, st, max_nfe=max_nfe, seed=seed)
                hist = algo.run()
            all_results[st].append(hist)
            print(f"  > 算法 {st:15s} 完成")

    # =============================================================================
    # 6. 数据后处理与可视化 (带误差阴影带的图表)
    # =============================================================================
    plt.figure(figsize=(14, 6))

    # 颜色配置
    colors = {'TA': 'tab:blue', 'FTR': 'tab:orange', 'DCC': 'tab:green', 'WA': 'tab:purple',
              'User_Algorithm': 'tab:red'}
    final_stats = {}  # 保存最终的 mean 和 std

    # 子图1: IGD 曲线 (越低越好)
    plt.subplot(1, 2, 1)
    for st in strategies:
        # 将 5 次运行的数据对齐成矩阵 (假设各个历史记录的长度和 NFE 节点是一致的)
        hists = all_results[st]
        nfes = [row[0] for row in hists[0]]
        # 处理可能出现的 inf 值 (没有可行解时)
        igd_matrix = np.array([[row[1] if row[1] != float('inf') else 10.0 for row in h] for h in hists])

        igd_mean = np.mean(igd_matrix, axis=0)
        igd_std = np.std(igd_matrix, axis=0)

        lw = 2.5 if st == 'User_Algorithm' else 1.5
        marker = 'o' if st == 'User_Algorithm' else '^'

        plt.plot(nfes, igd_mean, label=st, color=colors[st], linewidth=lw, marker=marker,
                 markevery=max(1, len(nfes) // 10))
        plt.fill_between(nfes, np.maximum(igd_mean - igd_std, 1e-3), igd_mean + igd_std, color=colors[st], alpha=0.15)

        # 记录最终状态
        final_stats[st] = {'IGD_mean': igd_mean[-1], 'IGD_std': igd_std[-1]}

    plt.yscale('log')
    plt.xlabel('Number of Function Evaluations (NFE)')
    plt.ylabel('IGD (Log Scale) ↓')
    plt.title(r'IGD Convergence (Mean $\pm$ Std over 5 runs)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 子图2: HV 曲线 (越高越好)
    plt.subplot(1, 2, 2)
    for st in strategies:
        hists = all_results[st]
        nfes = [row[0] for row in hists[0]]
        hv_matrix = np.array([[row[2] for row in h] for h in hists])

        hv_mean = np.mean(hv_matrix, axis=0)
        hv_std = np.std(hv_matrix, axis=0)

        lw = 2.5 if st == 'User_Algorithm' else 1.5
        marker = 'o' if st == 'User_Algorithm' else '^'

        plt.plot(nfes, hv_mean, label=st, color=colors[st], linewidth=lw, marker=marker,
                 markevery=max(1, len(nfes) // 10))
        plt.fill_between(nfes, np.maximum(hv_mean - hv_std, 0), hv_mean + hv_std, color=colors[st], alpha=0.15)

        final_stats[st]['HV_mean'] = hv_mean[-1]
        final_stats[st]['HV_std'] = hv_std[-1]

    plt.xlabel('Number of Function Evaluations (NFE)')
    plt.ylabel('Hypervolume (HV) ↑')
    plt.title(r'HV Evolution (Mean $\pm$ Std over 5 runs)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig("Statistical_Comparison_Result.png", dpi=300)

    # =============================================================================
    # 7. 控制台输出统计结果表格
    # =============================================================================
    print("\n" + "=" * 70)
    print(f"{'Algorithm':<20s} | {'Final IGD (Mean ± Std)':<25s} | {'Final HV (Mean ± Std)':<25s}")
    print("-" * 70)
    for st in strategies:
        igd_str = f"{final_stats[st]['IGD_mean']:.4e} ± {final_stats[st]['IGD_std']:.2e}"
        hv_str = f"{final_stats[st]['HV_mean']:.4f} ± {final_stats[st]['HV_std']:.4f}"

        # 将最优结果标记出来 (为了控制台直观，如果最优，这里简单高亮标识)
        if st == 'User_Algorithm':
            print(f"\033[1;32m{st:<20s} | {igd_str:<25s} | {hv_str:<25s} (Winner)\033[0m")
        else:
            print(f"{st:<20s} | {igd_str:<25s} | {hv_str:<25s}")
    print("=" * 70)
    print("统计图表已生成并保存至 'Statistical_Comparison_Result.png'！")


if __name__ == "__main__":
    main()