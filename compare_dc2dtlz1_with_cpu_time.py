#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一平台下的 DC2-DTLZ1 算法对比实验
新增：CPU seconds 精确计时（process_time，排除 I/O 和 sleep）
      每个算法每次 seed 单独计时，最终汇总 mean ± std
"""
from __future__ import annotations

import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
from pathlib import Path

try:
    from scipy.spatial.distance import cdist
except ImportError:
    cdist = None


# =============================================================================
# 计时器工具：统一封装，确保跨平台一致性
# =============================================================================
class CPUTimer:
    """
    使用 time.process_time() 测量 CPU 时间（仅计 CPU 消耗，排除 sleep/IO 等待）。
    适合在单线程/多进程环境下比较纯算法计算开销。

    用法：
        timer = CPUTimer()
        timer.start()
        ... # 算法运行
        elapsed = timer.stop()   # 返回本次 CPU seconds
    """
    def __init__(self):
        self._start: float | None = None

    def start(self) -> None:
        self._start = time.process_time()

    def stop(self) -> float:
        if self._start is None:
            raise RuntimeError("CPUTimer: 请先调用 start()")
        elapsed = time.process_time() - self._start
        self._start = None
        return float(elapsed)

    @staticmethod
    def now() -> float:
        """返回当前进程累计 CPU 时间（秒），可用于手动计时。"""
        return time.process_time()


# =============================================================================
# 1. 指标计算工具 (IGD & Monte Carlo HV)
# =============================================================================
def igd(PF_ref: np.ndarray, F: np.ndarray) -> float:
    if F.size == 0:
        return float("inf")
    if cdist is not None:
        d = cdist(PF_ref, F)
    else:
        d = np.sqrt(((PF_ref[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
    return float(np.mean(np.min(d, axis=1)))


def monte_carlo_hv(
    F: np.ndarray,
    ref_point: np.ndarray,
    num_samples: int = 100_000,
    seed: int = 0,
) -> float:
    """蒙特卡洛近似 HV（无需安装 pygmo）"""
    if F.size == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    samples = rng.uniform(0, ref_point, size=(num_samples, F.shape[1]))
    dom_mask = np.any(
        np.all(F[:, None, :] <= samples[None, :, :], axis=2), axis=0
    )
    return float(np.sum(dom_mask) / num_samples * np.prod(ref_point))


# =============================================================================
# 2. 基础组件与测试问题 (DC2_DTLZ1)
# =============================================================================
def _nondominated_mask(F: np.ndarray) -> np.ndarray:
    N = F.shape[0]
    if N == 0:
        return np.zeros(0, dtype=bool)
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


def pbi_measure(
    Fn: np.ndarray, W: np.ndarray, theta: float = 5.0
) -> Tuple[np.ndarray, np.ndarray]:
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


def niching_select_by_ref(
    F, CV, W, n_select, eps, prefer_eps_feasible, rng, theta=5.0
):
    N = len(F)
    if n_select >= N:
        return np.arange(N, dtype=np.int32)
    Fn = normalize_objectives(F)
    assoc, pbi = pbi_measure(Fn, W, theta)
    eps_feas = CV <= eps

    best = np.full(W.shape[0], -1, dtype=np.int32)
    for i in rng.permutation(N):
        k = assoc[i]
        if best[k] == -1:
            best[k] = i
            continue
        j = best[k]
        if prefer_eps_feasible and (eps_feas[i] != eps_feas[j]):
            if eps_feas[i]:
                best[k] = i
            continue
        cvi = 0.0 if CV[i] <= eps else CV[i]
        cvj = 0.0 if CV[j] <= eps else CV[j]
        if cvi < cvj or (cvi == cvj and pbi[i] < pbi[j]):
            best[k] = i

    chosen = best[best >= 0]
    if len(chosen) > n_select:
        return chosen[np.argsort(pbi[chosen])[:n_select]].astype(np.int32)
    if len(chosen) < n_select:
        score = (
            (~eps_feas).astype(np.float64) * 1e6
            + CV.astype(np.float64) * 1e3
            + pbi
        )
        rest = np.setdiff1d(np.arange(N), chosen)
        chosen = np.concatenate(
            [chosen, rest[np.argsort(score[rest])[: n_select - len(chosen)]]]
        )
    return chosen.astype(np.int32)


class DC2_DTLZ1:
    def __init__(self, dim=10, n_obj=3, band=1e-3):
        self.dim, self.n_obj, self.band = dim, n_obj, band

    def bounds(self):
        return np.zeros(self.dim, dtype=np.float32), np.ones(
            self.dim, dtype=np.float32
        )

    def evaluate(self, X):
        M = self.n_obj
        g = 100.0 * (
            (self.dim - M + 1)
            + np.sum(
                (X[:, M - 1 :] - 0.5) ** 2
                - np.cos(20.0 * np.pi * (X[:, M - 1 :] - 0.5)),
                axis=1,
            )
        )
        f = np.zeros((X.shape[0], M))
        f[:, 0] = 0.5 * (1.0 + g) * X[:, 0] * X[:, 1]
        f[:, 1] = 0.5 * (1.0 + g) * X[:, 0] * (1.0 - X[:, 1])
        f[:, 2] = 0.5 * (1.0 + g) * (1.0 - X[:, 0])
        g1 = np.abs(np.sum(f, axis=1) - (4.0 / 3.0)) - self.band
        return f, np.maximum(g1, 0.0), np.vstack([g1]).T

    def get_pf(self, n_points=4000):
        return (
            np.random.default_rng(0).dirichlet(np.ones(self.n_obj), n_points)
            * (4.0 / 3.0)
        )


# =============================================================================
# 3. 基线算法 (CMOEA-TA / FTR / DCC / WA)
# =============================================================================
class Baseline_CMOEA:
    def __init__(self, prob, strategy, max_nfe=50000, pop_size=100, seed=42):
        self.prob = prob
        self.strategy = strategy
        self.max_nfe = max_nfe
        self.pop_size = pop_size
        self.rng = np.random.default_rng(seed)
        self.W = generate_reference_directions(prob.n_obj, pop_size)
        self.ref_point = np.array([2.0, 2.0, 2.0])

    def standard_de_mutation(self, X):
        N, D = X.shape
        r1, r2, r3 = self.rng.integers(0, N, size=(3, N))
        V = X[r1] + 0.5 * (X[r2] - X[r3])
        mask = self.rng.random((N, D)) < 0.8
        mask[np.arange(N), self.rng.integers(0, D, size=N)] = True
        return np.clip(np.where(mask, V, X), 0, 1)

    def run(self) -> Tuple[list, float]:
        """
        返回 (history, cpu_seconds)
        history: [(nfe, igd_val, hv_val), ...]
        cpu_seconds: 本次运行消耗的 CPU 时间（秒）
        """
        timer = CPUTimer()
        timer.start()

        nfe = 0
        X = self.rng.random((self.pop_size, self.prob.dim))
        X_d = (
            self.rng.random((self.pop_size, self.prob.dim))
            if self.strategy == "DCC"
            else None
        )

        F, CV, _ = self.prob.evaluate(X)
        if X_d is not None:
            F_d, CV_d, _ = self.prob.evaluate(X_d)
            nfe += self.pop_size
        nfe += self.pop_size

        history = []
        check_interval = max(1, self.max_nfe // 10)

        while nfe <= self.max_nfe:
            prog = nfe / self.max_nfe

            if self.strategy == "TA":
                eps = np.max(CV) * (1 - prog / 0.4) if prog < 0.4 else 0.0
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U)
                nfe += self.pop_size
                X_pool = np.vstack([X, U])
                F_pool = np.vstack([F, F_u])
                CV_pool = np.hstack([CV, CV_u])
                idx = niching_select_by_ref(
                    F_pool, CV_pool, self.W, self.pop_size,
                    max(eps, 0), True, self.rng
                )
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            elif self.strategy == "FTR":
                eps = np.mean(CV) * 0.5
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U)
                nfe += self.pop_size
                X_pool = np.vstack([X, U])
                F_pool = np.vstack([F, F_u])
                CV_pool = np.hstack([CV, CV_u])
                idx = niching_select_by_ref(
                    F_pool, CV_pool, self.W, self.pop_size,
                    eps, True, self.rng
                )
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            elif self.strategy == "DCC":
                U_n = self.standard_de_mutation(X)
                U_d = self.standard_de_mutation(X_d)
                F_u, CV_u, _ = self.prob.evaluate(U_n)
                F_ud, CV_ud, _ = self.prob.evaluate(U_d)
                nfe += 2 * self.pop_size

                X_pool = np.vstack([X, U_n, U_d[:10]])
                F_pool = np.vstack([F, F_u, F_ud[:10]])
                CV_pool = np.hstack([CV, CV_u, CV_ud[:10]])
                idx_n = niching_select_by_ref(
                    F_pool, CV_pool, self.W, self.pop_size,
                    0, True, self.rng
                )
                X, F, CV = X_pool[idx_n], F_pool[idx_n], CV_pool[idx_n]

                Xd_pool = np.vstack([X_d, U_d, U_n[:10]])
                Fd_pool = np.vstack([F_d, F_ud, F_u[:10]])
                CVd_pool = np.hstack([CV_d, CV_ud, CV_u[:10]])
                idx_d = niching_select_by_ref(
                    Fd_pool, CVd_pool, self.W, self.pop_size,
                    1e9, False, self.rng
                )
                X_d, F_d, CV_d = Xd_pool[idx_d], Fd_pool[idx_d], CVd_pool[idx_d]

            elif self.strategy == "WA":
                U = self.standard_de_mutation(X)
                F_u, CV_u, _ = self.prob.evaluate(U)
                nfe += self.pop_size
                X_pool = np.vstack([X, U])
                F_pool = np.vstack([F, F_u])
                CV_pool = np.hstack([CV, CV_u])
                idx = niching_select_by_ref(
                    F_pool, CV_pool, self.W, self.pop_size,
                    1e-2, False, self.rng
                )
                X, F, CV = X_pool[idx], F_pool[idx], CV_pool[idx]

            # 记录关键节点指标
            if nfe % check_interval <= self.pop_size or nfe >= self.max_nfe:
                ndF = F[CV <= 1e-9]
                if len(ndF) > 0:
                    fronts = fast_nondominated_sort(ndF)
                    pf_approx = ndF[fronts[0]]
                    igd_val = igd(self.prob.get_pf(), pf_approx)
                    hv_val = monte_carlo_hv(pf_approx, self.ref_point)
                else:
                    igd_val, hv_val = float("inf"), 0.0
                history.append((nfe, igd_val, hv_val))

        cpu_seconds = timer.stop()
        return history, cpu_seconds


# =============================================================================
# 4. 接入您的算法
# =============================================================================
from integrated_cmoea_optimizer_dc2_final import Integrated_CMOEA_Optimizer


def run_user_algo(
    prob, max_nfe: int, seed: int, out_dir=None
) -> Tuple[list, float]:
    """
    返回 (processed_hist, cpu_seconds)
    cpu_seconds: 仅计算 opt.run() 的 CPU 时间（不含文件 I/O）
    """
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "output_integrated_cmoea"
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt = Integrated_CMOEA_Optimizer(
        prob,
        max_nfe=max_nfe,
        seed=seed,
        pop_init=100,
        pop_min=100,
        out_dir=out_dir,
        enable_plots=False,
    )

    # -------- 仅对 run() 计时（构造函数的 NFE 已包含在内，保持公平） --------
    timer = CPUTimer()
    timer.start()
    raw_hist = opt.run()
    cpu_seconds = timer.stop()

    processed_hist = [(h[0], h[1], h[2]) for h in raw_hist]
    return processed_hist, cpu_seconds


# =============================================================================
# 5. 主实验循环与统计分析
# =============================================================================
def main():
    prob = DC2_DTLZ1(dim=10, n_obj=3, band=1e-3)
    max_nfe = 50000
    seeds = [42, 43, 44, 45, 46]
    out_dir_user = Path(__file__).resolve().parent / "output_integrated_cmoea"
    strategies = ["TA", "FTR", "DCC", "WA", "User_Algorithm"]

    # all_results[st][seed_idx] = [(nfe, igd, hv), ...]
    all_results   = {st: [] for st in strategies}
    # cpu_records[st][seed_idx] = float (CPU seconds)
    cpu_records   = {st: [] for st in strategies}

    print(">>> 启动 5 次独立重复对比实验 (评估指标: IGD, HV, CPU seconds) <<<\n")

    for s_idx, seed in enumerate(seeds):
        print(f"--- 正在运行 Seed {seed} ({s_idx + 1}/5) ---")
        for st in strategies:
            if st == "User_Algorithm":
                hist, cpu_s = run_user_algo(
                    prob, max_nfe, seed, out_dir=out_dir_user
                )
            else:
                algo = Baseline_CMOEA(prob, st, max_nfe=max_nfe, seed=seed)
                hist, cpu_s = algo.run()

            all_results[st].append(hist)
            cpu_records[st].append(cpu_s)
            print(f"  > 算法 {st:15s} 完成  CPU time = {cpu_s:.2f} s")

    # =============================================================================
    # 6. 数据后处理与可视化（3 个子图：IGD / HV / CPU seconds）
    # =============================================================================
    colors = {
        "TA":             "tab:blue",
        "FTR":            "tab:orange",
        "DCC":            "tab:green",
        "WA":             "tab:purple",
        "User_Algorithm": "tab:red",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    final_stats = {}

    # ---- 子图 1：IGD 曲线 ----
    ax_igd = axes[0]
    for st in strategies:
        hists = all_results[st]
        nfes = [row[0] for row in hists[0]]
        igd_matrix = np.array(
            [[row[1] if row[1] != float("inf") else 10.0 for row in h]
             for h in hists]
        )
        igd_mean = np.mean(igd_matrix, axis=0)
        igd_std  = np.std(igd_matrix, axis=0)

        lw = 2.5 if st == "User_Algorithm" else 1.5
        mk = "o" if st == "User_Algorithm" else "^"
        ax_igd.plot(
            nfes, igd_mean, label=st, color=colors[st],
            linewidth=lw, marker=mk,
            markevery=max(1, len(nfes) // 10),
        )
        ax_igd.fill_between(
            nfes,
            np.maximum(igd_mean - igd_std, 1e-3),
            igd_mean + igd_std,
            color=colors[st], alpha=0.15,
        )
        final_stats[st] = {"IGD_mean": igd_mean[-1], "IGD_std": igd_std[-1]}

    ax_igd.set_yscale("log")
    ax_igd.set_xlabel("Number of Function Evaluations (NFE)")
    ax_igd.set_ylabel("IGD (Log Scale) ↓")
    ax_igd.set_title(r"IGD Convergence (Mean $\pm$ Std over 5 runs)")
    ax_igd.grid(True, alpha=0.3)
    ax_igd.legend()

    # ---- 子图 2：HV 曲线 ----
    ax_hv = axes[1]
    for st in strategies:
        hists = all_results[st]
        nfes = [row[0] for row in hists[0]]
        hv_matrix = np.array([[row[2] for row in h] for h in hists])
        hv_mean = np.mean(hv_matrix, axis=0)
        hv_std  = np.std(hv_matrix, axis=0)

        lw = 2.5 if st == "User_Algorithm" else 1.5
        mk = "o" if st == "User_Algorithm" else "^"
        ax_hv.plot(
            nfes, hv_mean, label=st, color=colors[st],
            linewidth=lw, marker=mk,
            markevery=max(1, len(nfes) // 10),
        )
        ax_hv.fill_between(
            nfes,
            np.maximum(hv_mean - hv_std, 0),
            hv_mean + hv_std,
            color=colors[st], alpha=0.15,
        )
        final_stats[st]["HV_mean"] = hv_mean[-1]
        final_stats[st]["HV_std"]  = hv_std[-1]

    ax_hv.set_xlabel("Number of Function Evaluations (NFE)")
    ax_hv.set_ylabel("Hypervolume (HV) ↑")
    ax_hv.set_title(r"HV Evolution (Mean $\pm$ Std over 5 runs)")
    ax_hv.grid(True, alpha=0.3)
    ax_hv.legend()

    # ---- 子图 3：CPU seconds 柱状图 ----
    ax_cpu = axes[2]
    cpu_means = []
    cpu_stds  = []
    for st in strategies:
        arr = np.array(cpu_records[st], dtype=np.float64)
        cpu_means.append(float(np.mean(arr)))
        cpu_stds.append(float(np.std(arr)))
        final_stats[st]["CPU_mean"] = float(np.mean(arr))
        final_stats[st]["CPU_std"]  = float(np.std(arr))

    x = np.arange(len(strategies))
    bar_colors = [colors[st] for st in strategies]
    bars = ax_cpu.bar(
        x, cpu_means, yerr=cpu_stds,
        color=bar_colors, alpha=0.8, capsize=6, width=0.6,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
    )

    # 在柱顶标注数值
    for bar, mean_val, std_val in zip(bars, cpu_means, cpu_stds):
        ax_cpu.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + std_val + max(cpu_means) * 0.01,
            f"{mean_val:.1f}s",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax_cpu.set_xticks(x)
    ax_cpu.set_xticklabels(strategies, rotation=20, ha="right", fontsize=9)
    ax_cpu.set_ylabel("CPU Time (seconds) ↓")
    ax_cpu.set_title("CPU Seconds per Run\n(Mean ± Std over 5 runs)")
    ax_cpu.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("Statistical_Comparison_Result_with_CPU.png", dpi=300)
    print("\n统计图表已保存至 'Statistical_Comparison_Result_with_CPU.png'")

    # =============================================================================
    # 7. 控制台统计表格（含 CPU seconds）
    # =============================================================================
    header = (
        f"\n{'=' * 92}\n"
        f"{'Algorithm':<20s} | {'Final IGD (Mean±Std)':<25s} | "
        f"{'Final HV (Mean±Std)':<25s} | {'CPU seconds (Mean±Std)':<22s}\n"
        f"{'-' * 92}"
    )
    print(header)

    for st in strategies:
        s = final_stats[st]
        igd_str = f"{s['IGD_mean']:.4e} ± {s['IGD_std']:.2e}"
        hv_str  = f"{s['HV_mean']:.4f} ± {s['HV_std']:.4f}"
        cpu_str = f"{s['CPU_mean']:.2f} ± {s['CPU_std']:.2f} s"

        if st == "User_Algorithm":
            print(
                f"\033[1;32m{st:<20s} | {igd_str:<25s} | "
                f"{hv_str:<25s} | {cpu_str:<22s}  ★\033[0m"
            )
        else:
            print(
                f"{st:<20s} | {igd_str:<25s} | "
                f"{hv_str:<25s} | {cpu_str:<22s}"
            )

    print("=" * 92)

    # =============================================================================
    # 8. 额外输出：CSV 格式的 CPU 明细（每次 seed 的原始数据）
    # =============================================================================
    print("\n--- CPU 时间明细 (每次 seed 的原始数据，单位：秒) ---")
    header_line = f"{'Algorithm':<20s} | " + " | ".join(
        [f"seed={s}" for s in seeds]
    ) + f" | {'Mean':>8s} | {'Std':>7s}"
    print(header_line)
    print("-" * len(header_line))
    for st in strategies:
        vals = cpu_records[st]
        vals_str = " | ".join([f"{v:>8.2f}" for v in vals])
        print(
            f"{st:<20s} | {vals_str} | "
            f"{np.mean(vals):>8.2f} | {np.std(vals):>7.2f}"
        )

    # 保存 CPU 明细到 CSV
    import csv
    with open("cpu_time_detail.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm"] + [f"seed_{s}" for s in seeds] + ["Mean", "Std"])
        for st in strategies:
            vals = cpu_records[st]
            writer.writerow(
                [st] + [f"{v:.4f}" for v in vals]
                + [f"{np.mean(vals):.4f}", f"{np.std(vals):.4f}"]
            )
    print("\nCPU 明细已保存至 'cpu_time_detail.csv'")


if __name__ == "__main__":
    main()
