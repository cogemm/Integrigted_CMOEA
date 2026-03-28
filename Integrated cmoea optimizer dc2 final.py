#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np


# =============================================================================
# Problem: DC2-DTLZ1 (3 objectives)
# =============================================================================
class DC2_DTLZ1:
    """
    DC2-DTLZ1（默认 M=3）。
    决策空间 [0,1]^D.

    关键性质（对调参/理解“为何难出可行解”非常重要）：
    对于 DTLZ1 的 3 目标定义：
        f0 = 0.5*(1+g)*x0*x1
        f1 = 0.5*(1+g)*x0*(1-x1)
        f2 = 0.5*(1+g)*(1-x0)
    可得：
        sum(f) = 0.5*(1+g)*(x0*x1 + x0*(1-x1) + (1-x0)) = 0.5*(1+g)
    约束 DC2 是：|sum(f) - 4/3| <= band
    等价于：|0.5*(1+g) - 4/3| <= band  =>  g ≈ 5/3（band 很小）
    而 g=100*(k + Σ((xi-0.5)^2 - cos(...))) 要接近 5/3 需要 tail 变量非常靠近 0.5（尺度约 1e-3 量级）。
    这就是为什么普通随机 + DE 很难在早期命中严格可行解。
    """

    def __init__(self, dim: int = 10, n_obj: int = 3, band: float = 1e-3):
        self.dim = int(dim)
        self.n_obj = int(n_obj)
        self.name = "DC2-DTLZ1"
        self.is_dtlz1 = True
        self.band = float(band)


        # DC2: |0.5*(1+g) - 4/3| <= band  ->  g ≈ 5/3
        self.g_target = 5.0 / 3.0
        # DTLZ1 near 0.5: g≈197400*sum(d^2) (rough scale), used to create a tiny direction when d=0
        self._typical_tail_l2 = float(np.sqrt(self.g_target / 197400.0))
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.zeros(self.dim, dtype=np.float32), np.ones(self.dim, dtype=np.float32)

    def evaluate(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        N = X.shape[0]
        M = self.n_obj

        g = 100.0 * (
            (self.dim - M + 1)
            + np.sum(
                (X[:, M - 1 :] - 0.5) ** 2 - np.cos(20.0 * np.pi * (X[:, M - 1 :] - 0.5)),
                axis=1,
            )
        )

        f = np.zeros((N, M), dtype=np.float32)
        f[:, 0] = 0.5 * (1.0 + g) * X[:, 0] * X[:, 1]
        f[:, 1] = 0.5 * (1.0 + g) * X[:, 0] * (1.0 - X[:, 1])
        f[:, 2] = 0.5 * (1.0 + g) * (1.0 - X[:, 0])

        sumF = np.sum(f, axis=1)
        g1 = np.abs(sumF - (4.0 / 3.0)) - self.band
        CV_raw = np.maximum(g1, 0.0).astype(np.float32)
        G = np.vstack([g1]).T.astype(np.float32)
        return f, CV_raw, G

    # --- 关键：可行域引导采样（对 DC2-DTLZ1/2/3 这类“极窄边界”很有效） ---
    def seed_near_feasible(self, n: int, rng: np.random.Generator, sigma: float = 1e-3) -> np.ndarray:
        """
        生成“更可能接近 g≈5/3 的解”的采样。
        直觉：让 tail 变量围绕 0.5 以 ~1e-3 的尺度抖动，可以显著提高命中 g≈5/3 的概率。
        """
        n = int(n)
        M = self.n_obj
        X = rng.random((n, self.dim), dtype=np.float32)
        tail = 0.5 + rng.normal(0.0, sigma, size=(n, self.dim - (M - 1))).astype(np.float32)
        tail = np.clip(tail, 0.0, 1.0)
        X[:, M - 1 :] = tail
        return X


    def _g(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        M = self.n_obj
        return 100.0 * (
            (self.dim - M + 1)
            + np.sum(
                (X[:, M - 1 :] - 0.5) ** 2 - np.cos(20.0 * np.pi * (X[:, M - 1 :] - 0.5)),
                axis=1,
            )
        )

    def repair(self, X: np.ndarray, rng: np.random.Generator, n_bisect: int = 18) -> np.ndarray:
        """Project tail variables so that g ≈ g_target (stable even for very narrow feasible band)."""
        X = np.asarray(X, dtype=np.float32)
        if X.size == 0:
            return X
        Xr = X.copy()
        M = self.n_obj

        tail0 = Xr[:, M - 1 :]
        d0 = (tail0 - 0.5).astype(np.float32)

        nrm = np.linalg.norm(d0, axis=1)
        zero = nrm < 1e-12
        if np.any(zero):
            dd = rng.normal(0.0, 1.0, size=(int(np.sum(zero)), d0.shape[1])).astype(np.float32)
            dd /= np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-12)
            dd *= np.float32(self._typical_tail_l2)
            d0[zero] = dd

        max_abs = np.max(np.abs(d0), axis=1).astype(np.float32) + 1e-12
        s_max = (0.5 / max_abs).astype(np.float32)

        s_low = np.zeros(len(Xr), dtype=np.float32)
        s_high = np.minimum(np.ones(len(Xr), dtype=np.float32), s_max)

        def g_at(s: np.ndarray) -> np.ndarray:
            Xr[:, M - 1 :] = 0.5 + (s[:, None] * d0)
            return self._g(Xr).astype(np.float64)

        g_high = g_at(s_high)
        need = g_high < self.g_target

        # expand bracket (keep shapes consistent)
        for _ in range(12):
            if not np.any(need):
                break
            idx = np.where(need)[0]
            s_new = np.minimum(s_high[idx] * 2.0, s_max[idx])
            stuck = np.abs(s_new - s_high[idx]) < 1e-12
            s_high[idx] = s_new
            g_high = g_at(s_high)
            need = g_high < self.g_target
            # if a point is stuck at s_max, stop expanding it
            if np.any(stuck):
                need[idx[stuck]] = False

        # bisection
        for _ in range(int(n_bisect)):
            s_mid = 0.5 * (s_low + s_high)
            g_mid = g_at(s_mid)
            lo = g_mid < self.g_target
            s_low[lo] = s_mid[lo]
            s_high[~lo] = s_mid[~lo]

        Xr[:, M - 1 :] = np.clip(0.5 + s_high[:, None] * d0, 0.0, 1.0)
        return Xr

    def seed_from_reference_vectors(self, W: np.ndarray, rng: np.random.Generator, sigma: float = 1e-3) -> np.ndarray:
        """Reference-vector-guided seeding for better PF coverage; then repaired onto the narrow DC2 boundary."""
        W = np.asarray(W, dtype=np.float32)
        n = W.shape[0]
        M = self.n_obj
        if M != 3:
            X = self.seed_near_feasible(n, rng, sigma=sigma)
            return self.repair(X, rng=rng)

        X = rng.random((n, self.dim), dtype=np.float32)
        s = W[:, 0] + W[:, 1]
        X[:, 0] = np.clip(s, 0.0, 1.0)
        X[:, 1] = np.clip(np.where(s > 1e-12, W[:, 0] / np.maximum(s, 1e-12), 0.5), 0.0, 1.0)

        tail = 0.5 + rng.normal(0.0, sigma, size=(n, self.dim - (M - 1))).astype(np.float32)
        X[:, M - 1 :] = np.clip(tail, 0.0, 1.0)
        return self.repair(X, rng=rng)

    def get_pf(self, n_points: int = 4000) -> np.ndarray:
        rng = np.random.default_rng(0)
        w = rng.dirichlet(np.ones(self.n_obj), n_points).astype(np.float32)
        return w * (4.0 / 3.0)

    def hv_ref_upper_bound(self) -> np.ndarray:
        return np.array([2.0, 2.0, 2.0], dtype=np.float64)


# =============================================================================
# Metrics & MO utilities
# =============================================================================
def igd(PF_ref: np.ndarray, F: np.ndarray) -> float:
    PF_ref = np.asarray(PF_ref, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    if F.size == 0:
        return float("inf")
    try:
        from scipy.spatial.distance import cdist  # type: ignore

        d = cdist(PF_ref, F)
        return float(np.mean(np.min(d, axis=1)))
    except Exception:
        d = np.sqrt(((PF_ref[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
        return float(np.mean(np.min(d, axis=1)))


def _nondominated_mask(F: np.ndarray) -> np.ndarray:
    """
    返回第一前沿（non-dominated set）的布尔 mask。
    复杂度 O(N^2*M)，但用 numpy 广播向量化，速度通常显著快于 Python 双层循环（N<=~1000 时适用）。
    """
    F = np.asarray(F, dtype=np.float64)
    N = F.shape[0]
    if N == 0:
        return np.zeros(0, dtype=bool)
    # dom[i,j]=True 表示 i 支配 j
    le = F[:, None, :] <= F[None, :, :]
    lt = F[:, None, :] < F[None, :, :]
    dom = np.all(le, axis=2) & np.any(lt, axis=2)
    dominated = np.any(dom, axis=0)
    return ~dominated


def fast_nondominated_sort(F: np.ndarray) -> List[List[int]]:
    """
    向量化的非支配排序（逐前沿剥离）。
    对本项目的典型规模（几百个个体、<=10 目标）足够快且实现简单。
    """
    F = np.asarray(F, dtype=np.float64)
    N = F.shape[0]
    fronts: List[List[int]] = []
    if N == 0:
        return fronts

    remain = np.arange(N, dtype=np.int32)
    while remain.size > 0:
        mask = _nondominated_mask(F[remain])
        front = remain[mask].tolist()
        fronts.append(front)
        remain = remain[~mask]
    return fronts



def crowding_distance(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    N, M = F.shape
    if N <= 2:
        return np.full(N, np.inf)
    dist = np.zeros(N, dtype=np.float64)
    for m in range(M):
        idx = np.argsort(F[:, m])
        dist[idx[0]] = np.inf
        dist[idx[-1]] = np.inf
        fmin, fmax = F[idx[0], m], F[idx[-1], m]
        if fmax - fmin <= 1e-12:
            continue
        norm = fmax - fmin
        dist[idx[1:-1]] += (F[idx[2:], m] - F[idx[:-2], m]) / norm
    return dist


def hypervolume_metrics(F: np.ndarray, ref_raw: np.ndarray, mc_samples: int = 20000, seed: int = 0) -> Tuple[float, float]:
    if F is None or len(F) == 0:
        return 0.0, 0.0
    F = np.asarray(F, dtype=np.float64)
    ref_raw = np.asarray(ref_raw, dtype=np.float64)
    mask = np.all(F <= ref_raw, axis=1)
    F = F[mask]
    if len(F) == 0:
        return 0.0, 0.0

    fronts = fast_nondominated_sort(F)
    if not fronts or not fronts[0]:
        return 0.0, 0.0
    F_nd = F[fronts[0]]

    try:
        import pygmo as pg  # type: ignore

        hv = pg.hypervolume(F_nd).compute(ref_raw)
        ideal = np.min(F_nd, axis=0)
        diff = ref_raw - ideal
        diff[diff < 1e-9] = 1.0
        F_norm = (F_nd - ideal) / diff
        nhv = pg.hypervolume(F_norm).compute(np.ones_like(ref_raw))
        return float(hv), float(nhv)
    except Exception:
        rng = np.random.default_rng(seed)
        mins = np.min(F_nd, axis=0)
        samples = rng.uniform(mins, ref_raw, size=(mc_samples, F_nd.shape[1]))
        dominated = np.any(np.all(F_nd[:, None, :] <= samples[None, :, :], axis=2), axis=0)
        ratio = float(np.mean(dominated))
        total_vol = float(np.prod(ref_raw - mins))
        return ratio * total_vol, ratio


# =============================================================================
# Reference directions & niching (PBI)
# =============================================================================
def _simplex_lattice(M: int, H: int) -> np.ndarray:
    out: List[List[int]] = []

    def rec(prefix: List[int], left: int, k: int):
        if k == M - 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i, k + 1)

    rec([], H, 0)
    W = np.asarray(out, dtype=np.float64) / float(H)
    W[W < 1e-12] = 1e-12
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def generate_reference_directions(M: int, n_points: int, max_H: int = 40) -> np.ndarray:
    for H in range(1, max_H + 1):
        if math.comb(H + M - 1, M - 1) >= n_points:
            return _simplex_lattice(M, H)
    rng = np.random.default_rng(0)
    W = rng.random((n_points, M))
    W[W < 1e-12] = 1e-12
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def normalize_objectives(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    ideal = np.min(F, axis=0)
    nadir = np.max(F, axis=0)
    diff = nadir - ideal
    diff[diff < 1e-12] = 1.0
    return np.clip((F - ideal) / diff, 0.0, 1e9)


def pbi_measure(Fn: np.ndarray, W: np.ndarray, theta: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    Fn = np.asarray(Fn, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    Fn_unit = Fn / (np.linalg.norm(Fn, axis=1, keepdims=True) + 1e-12)

    # IMPORTANT: normalize reference vectors to avoid norm bias (otherwise solutions collapse to simplex corners)
    W_unit = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

    cos = Fn_unit @ W_unit.T
    assoc = np.argmax(cos, axis=1)
    w = W_unit[assoc]
    d1 = np.sum(Fn * w, axis=1)
    proj = d1[:, None] * w
    d2 = np.linalg.norm(Fn - proj, axis=1)
    return assoc.astype(np.int32), (d1 + theta * d2)


def niching_select_by_ref(
    F: np.ndarray,
    CV: np.ndarray,
    CV_raw: np.ndarray,
    W: np.ndarray,
    n_select: int,
    eps: float,
    prefer_eps_feasible: bool,
    rng: np.random.Generator,
    theta: float = 5.0,
) -> np.ndarray:
    N = len(F)
    if n_select >= N:
        return np.arange(N, dtype=np.int32)

    Fn = normalize_objectives(F)
    assoc, pbi = pbi_measure(Fn, W, theta=theta)
    eps_feas = CV <= eps

    best = np.full(W.shape[0], -1, dtype=np.int32)
    for i in rng.permutation(N):
        k = assoc[i]
        if best[k] == -1:
            best[k] = i
            continue
        j = best[k]
        if prefer_eps_feasible and (eps_feas[i] != eps_feas[j]):
            if eps_feas[i] and not eps_feas[j]:
                best[k] = i
            continue
        cvi = 0.0 if CV[i] <= eps else float(CV[i])
        cvj = 0.0 if CV[j] <= eps else float(CV[j])
        if (cvi < cvj) or (cvi == cvj and pbi[i] < pbi[j]):
            best[k] = i

    chosen = best[best >= 0]
    if len(chosen) > n_select:
        srt = np.argsort(pbi[chosen] + 1e-12 * rng.random(len(chosen)))
        return chosen[srt[:n_select]].astype(np.int32)

    if len(chosen) < n_select:
        feas_flag = (~eps_feas).astype(np.int32) if prefer_eps_feasible else np.zeros_like(eps_feas, dtype=np.int32)
        score = feas_flag.astype(np.float64) * 1e6 + CV.astype(np.float64) * 1e3 + pbi
        rest = np.setdiff1d(np.arange(N, dtype=np.int32), chosen, assume_unique=False)
        srt = rest[np.argsort(score[rest] + 1e-12 * rng.random(len(rest)))]
        need = n_select - len(chosen)
        chosen = np.concatenate([chosen, srt[:need]])
    return chosen.astype(np.int32)


# =============================================================================
# Weak dominance (WA) & CDP
# =============================================================================
def weak_constraint_dominates(f1: np.ndarray, cv1: float, f2: np.ndarray, cv2: float, eps: float) -> bool:
    if cv1 <= eps and cv2 <= eps:
        return bool(np.all(f1 <= f2) and np.any(f1 < f2))
    if cv1 <= eps and cv2 > eps:
        return True
    if cv1 > eps and cv2 <= eps:
        return False
    return cv1 < cv2


def cdp_better(f1: np.ndarray, cv1_raw: float, f2: np.ndarray, cv2_raw: float, tol: float = 1e-9) -> bool:
    feas1 = cv1_raw <= tol
    feas2 = cv2_raw <= tol
    if feas1 and feas2:
        return bool(np.all(f1 <= f2) and np.any(f1 < f2))
    if feas1 and not feas2:
        return True
    if not feas1 and feas2:
        return False
    return cv1_raw < cv2_raw


# =============================================================================
# Archive
# =============================================================================
class Archive:
    def __init__(self, max_size: int, dim: int, n_obj: int):
        self.max_size = int(max_size)
        self.dim = int(dim)
        self.n_obj = int(n_obj)
        self.X = np.empty((0, dim), dtype=np.float32)
        self.F = np.empty((0, n_obj), dtype=np.float32)
        self.CV = np.empty((0,), dtype=np.float32)       # transformed
        self.CV_raw = np.empty((0,), dtype=np.float32)   # raw

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def merge(self, X: np.ndarray, F: np.ndarray, CV: np.ndarray, CV_raw: np.ndarray):
        if len(X) == 0:
            return
        self.X = np.vstack([self.X, X]).astype(np.float32)
        self.F = np.vstack([self.F, F]).astype(np.float32)
        self.CV = np.hstack([self.CV, CV]).astype(np.float32)
        self.CV_raw = np.hstack([self.CV_raw, CV_raw]).astype(np.float32)

    def truncate_by_crowding(self):
        if len(self) <= self.max_size:
            return
        fronts = fast_nondominated_sort(self.F)
        keep: List[int] = []
        for fr in fronts:
            if len(keep) + len(fr) <= self.max_size:
                keep.extend(fr)
            else:
                cd = crowding_distance(self.F[fr])
                order = np.argsort(-cd)
                need = self.max_size - len(keep)
                keep.extend(np.asarray(fr)[order[:need]].tolist())
                break
        keep = np.asarray(keep, dtype=np.int32)
        self.X, self.F, self.CV, self.CV_raw = self.X[keep], self.F[keep], self.CV[keep], self.CV_raw[keep]

    def truncate_by_niching(self, W: np.ndarray, eps: float, prefer_eps_feasible: bool, rng: np.random.Generator):
        if len(self) <= self.max_size:
            return
        idx = niching_select_by_ref(self.F, self.CV, self.CV_raw, W, self.max_size, eps=eps,
                                    prefer_eps_feasible=prefer_eps_feasible, rng=rng)
        self.X, self.F, self.CV, self.CV_raw = self.X[idx], self.F[idx], self.CV[idx], self.CV_raw[idx]

    def sampleX(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if len(self) == 0 or n <= 0:
            return np.empty((0, self.dim), dtype=np.float32)
        n = min(n, len(self))
        idx = rng.choice(len(self), size=n, replace=False)
        return self.X[idx]


# =============================================================================
# Integrated Optimizer
# =============================================================================
class Integrated_CMOEA_Optimizer:
    def __init__(
        self,
        prob,
        max_nfe: int = 100000,
        seed: int = 42,
        pop_init: int = 320,
        pop_min: int = 320,
        H: int = 22,
        stage2_ratio: float = 0.45,
        stage2_ca_share: float = 0.70,
        eta_m_stage1: float = 15.0,
        eta_m_stage2: float = 40.0,
        feas_tol: float = 1e-9,          # 重要：CV_raw 是 max(...,0)，所以 tol 用于浮点误差
        log_interval: int = 2000,
        out_dir: str | Path = "./output_integrated_cmoea_v2",
        enable_plots: bool = True,
        # --- 新增：可行域引导采样的预算/强度 ---
        init_seed_trials_factor: int = 10,   # 初始化额外采样倍数（每个种群）
        probe_rate: float = 0.30,            # stage1 前期每代探针占 pop 的比例
        probe_until_progress: float = 0.25,  # 只在早期做探针（预算可控）
        pf_inject_rate: float = 0.08,          # stage2 每代 PF 覆盖注入比例（建议 0.05~0.10）
        seed_sigma: float = 1e-3,            # DC2-DTLZ1 推荐 1e-3
    ):
        self.prob = prob
        self.dim = int(prob.dim)
        self.n_obj = int(prob.n_obj)
        self.xl, self.xu = prob.bounds()

        self.max_nfe = int(max_nfe)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # LPSR
        self.n_init = int(pop_init)
        self.n_min = int(pop_min)
        self.pop_size = self.n_init

        # LSHADE memories (two populations)
        self.H = int(H)
        self.mem_F_r = np.full(self.H, 0.5, dtype=np.float32)
        self.mem_CR_r = np.full(self.H, 0.8, dtype=np.float32)
        self.mem_F_d = np.full(self.H, 0.5, dtype=np.float32)
        self.mem_CR_d = np.full(self.H, 0.8, dtype=np.float32)
        self.k_r = 0
        self.k_d = 0

        # stage + epsilon (log-scale CV)
        self.stage2_ratio = float(stage2_ratio)
        self.stage2_ca_share = float(stage2_ca_share)
        self.stage = 1
        self.feas_tol = float(feas_tol)
        self.eps_min = float(np.log1p(self.feas_tol))
        self.eps = None
        # --- feedback epsilon tracking (FTCR/FTR-style) ---
        self.strict_ratio_threshold = 0.05     # strict-feasible ratio threshold
        self.strict_stable_gens = 3            # require stability for a few generations
        self.min_progress_for_stage2 = 0.20    # allow early switch if feasible emerges
        self._strict_stable_cnt = 0

        # strict-feasible target schedule (used to modulate epsilon)
        self.strict_ratio_target_min = 0.02
        self.strict_ratio_target_max = 0.12
        self.eps_feedback_gain = 1.5

        # --- micro-polish in stage2 (DTLZ1-tail aware) ---
        self.polish_top_frac = 0.10            # top 10% parents
        self.polish_gamma = 0.15               # pull strength towards 0.5
        self.polish_sigma = float(seed_sigma)  # micro noise std

        # --- CA<->DA exchange in stage2 (TwoArchRH-like) ---
        self.ca_da_exchange_rate = 0.10        # replace 10% of CA when crowded
        self.ca_crowding_median_threshold = 0.15

        self.eps_max = None

        # polynomial mutation schedule (eta 越大 => 扰动越小，更细腻)
        self.eta_m_stage1 = float(eta_m_stage1)
        self.eta_m_stage2 = float(eta_m_stage2)

        # ref directions
        self.W = generate_reference_directions(self.n_obj, n_points=self.n_init)
        # archives
        # CA：收敛归档（固定容量，不随 LPSR 缩小）
        self.ca_capacity = 2 * self.n_init
        self.CA = Archive(self.ca_capacity, self.dim, self.n_obj)
        # DA：多样性归档（随 pop 缩小）
        self.DA = Archive(self.pop_size, self.dim, self.n_obj)
        # IA：潜力不可行归档（随 pop 缩小）
        self.IA = Archive(self.pop_size, self.dim, self.n_obj)

        # pops: Regular / Driving
        self.Xr = None
        self.Fr = None
        self.CVr = None
        self.CVr_raw = None

        self.Xd = None
        self.Fd = None
        self.CVd = None
        self.CVd_raw = None

        # metrics refs
        self.PF_ref = getattr(self.prob, "get_pf", lambda n_points=2000: None)(n_points=2000)
        self.hv_ref = getattr(self.prob, "hv_ref_upper_bound", lambda: np.ones(self.n_obj) * 2.0)()

        # logging/output
        self.nfe = 0
        self.gen = 0
        self.log_interval = int(log_interval)
        self.next_log = self.log_interval
        self.history: List[Tuple[int, float, float, float, float, int, int, float]] = []  # +minCVraw

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.enable_plots = bool(enable_plots)
        self._mpl_ok = False
        if self.enable_plots:
            try:
                import matplotlib
                matplotlib.use("Agg")  # 强制非交互后端，避免无 display 时 hang
                import matplotlib.pyplot as plt  # noqa: F401
                self._mpl_ok = True
            except Exception:
                self._mpl_ok = False

        # --- seeding/probing ---
        self.init_seed_trials_factor = int(init_seed_trials_factor)
        self.probe_rate = float(probe_rate)
        self.probe_until_progress = float(probe_until_progress)
        self.pf_inject_rate = float(pf_inject_rate)
        self.seed_sigma = float(seed_sigma)
        self.has_seeder = hasattr(self.prob, "seed_near_feasible") and callable(getattr(self.prob, "seed_near_feasible"))

        self._initialize()

    # -------- CV transform --------
    @staticmethod
    def cv_transform(CV_raw: np.ndarray) -> np.ndarray:
        # 关键：压缩尺度让 epsilon 跟踪更稳定
        return np.log1p(np.maximum(CV_raw, 0.0)).astype(np.float32)

    # -------- initialization --------
    def _logistic_initialization(self, pop_size: int) -> np.ndarray:
        X = np.zeros((pop_size, self.dim), dtype=np.float32)
        z = self.rng.random(self.dim)
        mu = 4.0
        for i in range(pop_size):
            for _ in range(10):
                z = mu * z * (1.0 - z)
            z = mu * z * (1.0 - z)
            X[i] = self.xl + z * (self.xu - self.xl)
        return X

    def _try_seed_pool(self, n_trials: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.has_seeder or n_trials <= 0:
            return (np.empty((0, self.dim), dtype=np.float32),
                    np.empty((0, self.n_obj), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.float32))
        Xs = self.prob.seed_near_feasible(n_trials, self.rng, sigma=self.seed_sigma)
        Fs, CVs_raw, _ = self.prob.evaluate(Xs)
        CVs = self.cv_transform(CVs_raw)
        self.nfe += len(Xs)
        return Xs, Fs, CVs, CVs_raw

    def _initialize(self):
        # base
        Xr0 = self._logistic_initialization(self.pop_size)
        Xd0 = self._logistic_initialization(self.pop_size)

        # seed pool (工程上非常关键：极窄可行域问题必须有“边界引导采样/探针”)
        n_trials = self.init_seed_trials_factor * self.pop_size
        Xs, Fs, CVs, CVs_raw = self._try_seed_pool(n_trials)

        # evaluate base
        Fr0, CVr0_raw, _ = self.prob.evaluate(Xr0)
        Fd0, CVd0_raw, _ = self.prob.evaluate(Xd0)
        CVr0 = self.cv_transform(CVr0_raw)
        CVd0 = self.cv_transform(CVd0_raw)
        self.nfe += 2 * self.pop_size

        # mix seeds into both populations (take best CV seeds)
        if len(Xs) > 0:
            n_seed = int(0.5 * self.pop_size)
            idx_best = np.argsort(CVs_raw)[:n_seed]
            # for regular pop
            Xr0[:n_seed] = Xs[idx_best]
            Fr0[:n_seed] = Fs[idx_best]
            CVr0[:n_seed] = CVs[idx_best]
            CVr0_raw[:n_seed] = CVs_raw[idx_best]
            # for driving pop (same seeds but shuffled to diversify)
            idx2 = self.rng.permutation(idx_best)
            Xd0[:n_seed] = Xs[idx2]
            Fd0[:n_seed] = Fs[idx2]
            CVd0[:n_seed] = CVs[idx2]
            CVd0_raw[:n_seed] = CVs_raw[idx2]

        self.Xr, self.Fr, self.CVr, self.CVr_raw = Xr0, Fr0, CVr0, CVr0_raw
        self.Xd, self.Fd, self.CVd, self.CVd_raw = Xd0, Fd0, CVd0, CVd0_raw

        # epsilon init: use quantile feedback target (avoid ratio=0 explosion)
        cv0 = np.hstack([self.CVr, self.CVd])
        self.eps_max = float(np.quantile(cv0, 0.95)) if len(cv0) else 1.0
        self.eps = float(np.clip(np.quantile(self.CVr, 0.30), self.eps_min, self.eps_max))

        # initial archives
        X0 = np.vstack([self.Xr, self.Xd])
        F0 = np.vstack([self.Fr, self.Fd])
        CV0 = np.hstack([self.CVr, self.CVd])
        CV0_raw = np.hstack([self.CVr_raw, self.CVd_raw])
        self._update_archives(X0, F0, CV0, CV0_raw)

    # -------- epsilon feedback tracking (FTR/TA style) --------
    def _update_epsilon(self, progress: float):
        """Feedback epsilon tracking (FTCR/FTR-style).

        - 基于 CV 分位数估计 epsilon（确保始终存在“边界内样本”形成选择压力）
        - 用严格可行比例（raw CV <= feas_tol）反馈调节收缩速度：
            * 可行太少 => 放松（epsilon 更大）
            * 可行太多 => 收紧更快（epsilon 更小）
        - stage2 切换：达到 stage2_ratio 或严格可行比例稳定达到阈值
        """
        if self.stage >= 2:
            self.eps = self.eps_min
            return

        cv = self.CVr
        if cv is None or len(cv) == 0:
            cv = np.array([self.eps_min], dtype=float)
        else:
            cv = cv[np.isfinite(cv)]
            if len(cv) == 0:
                cv = np.array([self.eps_min], dtype=float)

        if self.eps is None:
            self.eps = float(np.max(cv))

        # base target quantile increases with progress
        base_target = float(np.clip(0.20 + 0.45 * progress, 0.20, 0.65))

        # strict-feasible ratio (raw CV) feedback
        strict_ratio = float(np.mean(self.CVr_raw <= self.feas_tol)) if (self.CVr_raw is not None and len(self.CVr_raw)) else 0.0
        strict_star = float(np.clip(
            self.strict_ratio_target_min
            + (self.strict_ratio_target_max - self.strict_ratio_target_min) * progress,
            self.strict_ratio_target_min,
            self.strict_ratio_target_max,
        ))

        target = float(np.clip(base_target + self.eps_feedback_gain * (strict_star - strict_ratio), 0.20, 0.90))
        eps_target = float(np.quantile(cv, target))

        # smooth tracking
        rho = 0.35
        self.eps = float((1 - rho) * self.eps + rho * eps_target)
        self.eps = float(np.clip(self.eps, self.eps_min, float(np.max(cv))))

        # stage2 switching
        if progress >= self.stage2_ratio:
            self.stage = 2
            self.eps = self.eps_min
            return

        # early switch if strict-feasible ratio is stable
        if progress >= self.min_progress_for_stage2:
            if strict_ratio >= self.strict_ratio_threshold:
                self._strict_stable_cnt += 1
            else:
                self._strict_stable_cnt = 0

            if self._strict_stable_cnt >= self.strict_stable_gens:
                self.stage = 2
                self.eps = self.eps_min
                return

    def _eta_m(self, progress: float) -> float:
        """Stage-aware eta for polynomial mutation.

        - eta 越大：扰动越小（更细的局部开发）
        - eta 越小：扰动越大（更强的跳跃/探索）

        调度策略：
        - Stage 1：从 eta_m_stage1 平滑抬升到 eta_m_stage2（靠近切换点逐步变细）
        - Stage 2：固定 eta_m_stage2（稳定精修）
        """
        if self.stage >= 2:
            return float(self.eta_m_stage2)

        denom = max(self.stage2_ratio, 1e-9)
        t = float(np.clip(progress / denom, 0.0, 1.0))
        t = t ** 1.5
        return float(self.eta_m_stage1 + (self.eta_m_stage2 - self.eta_m_stage1) * t)

    # -------- polynomial mutation --------
    def _polynomial_mutation(self, X: np.ndarray, eta_m: float = 20.0, prob: Optional[float] = None) -> np.ndarray:
        if prob is None:
            prob = 1.0 / self.dim
        X = X.astype(np.float32, copy=True)
        N, D = X.shape
        mask = self.rng.random((N, D)) < prob
        if not np.any(mask):
            return X

        xl = self.xl[None, :]
        xu = self.xu[None, :]

        val = X[mask].astype(np.float64)
        lb = np.broadcast_to(xl, (N, D))[mask].astype(np.float64)
        ub = np.broadcast_to(xu, (N, D))[mask].astype(np.float64)

        r = self.rng.random(val.shape[0])
        delta1 = (val - lb) / (ub - lb + 1e-12)
        delta2 = (ub - val) / (ub - lb + 1e-12)
        mut_pow = 1.0 / (eta_m + 1.0)

        deltaq = np.zeros_like(val)
        m1 = r < 0.5
        xy1 = 1.0 - delta1[m1]
        val1 = 2.0 * r[m1] + (1.0 - 2.0 * r[m1]) * (xy1 ** (eta_m + 1.0))
        deltaq[m1] = (val1 ** mut_pow) - 1.0

        m2 = ~m1
        xy2 = 1.0 - delta2[m2]
        val2 = 2.0 * (1.0 - r[m2]) + 2.0 * (r[m2] - 0.5) * (xy2 ** (eta_m + 1.0))
        deltaq[m2] = 1.0 - (val2 ** mut_pow)

        val_mut = val + deltaq * (ub - lb)
        val_mut = np.clip(val_mut, lb, ub)
        X[mask] = val_mut.astype(np.float32)
        return X

    # -------- LSHADE params sampling --------
    def _sample_F_CR(self, mem_F: np.ndarray, mem_CR: np.ndarray, N: int) -> Tuple[np.ndarray, np.ndarray]:
        idxs = self.rng.integers(0, self.H, size=N)
        Fi = mem_F[idxs] + 0.1 * self.rng.standard_cauchy(N).astype(np.float32)
        while np.any(Fi <= 0):
            bad = Fi <= 0
            Fi[bad] = mem_F[idxs[bad]] + 0.1 * self.rng.standard_cauchy(np.sum(bad)).astype(np.float32)
        Fi = np.clip(Fi, 0.0, 1.0).astype(np.float32)
        CRi = self.rng.normal(mem_CR[idxs], 0.1, size=N).astype(np.float32)
        CRi = np.clip(CRi, 0.0, 1.0).astype(np.float32)
        return Fi, CRi

    # -------- pbest selection --------
    def _pbest_regular(self, F: np.ndarray, CV: np.ndarray, eps: float, progress: float) -> np.ndarray:
        N = len(F)
        p_best_num = max(2, int(max(0.05, 0.2 * (1.0 - progress)) * N))
        eps_feas = CV <= eps
        Fn = normalize_objectives(F)
        scalar = np.sum(Fn, axis=1)
        score = (~eps_feas).astype(np.int32) * 1e6 + CV.astype(np.float64) * 1e3 + scalar
        top = np.argsort(score)[:p_best_num]
        return self.rng.choice(top, size=N, replace=True)

    def _pbest_driving(self, F: np.ndarray, progress: float) -> np.ndarray:
        N = len(F)
        p_best_num = max(2, int(max(0.05, 0.2 * (1.0 - progress)) * N))
        fronts = fast_nondominated_sort(F)
        elite: List[int] = []
        for fr in fronts:
            elite.extend(fr)
            if len(elite) >= p_best_num:
                elite = elite[:p_best_num]
                break
        elite = np.asarray(elite, dtype=np.int32)
        return self.rng.choice(elite, size=N, replace=True)

    # -------- offspring generation (enhanced LSHADE) --------
    def _de_offspring(
        self,
        X: np.ndarray,
        F: np.ndarray,
        CV: np.ndarray,
        mem_F: np.ndarray,
        mem_CR: np.ndarray,
        archive_pool: np.ndarray,
        mode: str,
        eps: float,
        progress: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = X.shape[0]
        Fi, CRi = self._sample_F_CR(mem_F, mem_CR, N)

        if mode == "regular":
            idx_pbest = self._pbest_regular(F, CV, eps=eps, progress=progress)
        else:
            idx_pbest = self._pbest_driving(F, progress=progress)
        X_pbest = X[idx_pbest]

        idx_r1 = self.rng.integers(0, N, size=N)
        collision = idx_r1 == np.arange(N)
        if np.any(collision):
            idx_r1[collision] = self.rng.integers(0, N, size=np.sum(collision))
        X_r1 = X[idx_r1]

        X_comb = np.vstack([X, archive_pool]).astype(np.float32) if archive_pool.size > 0 else X
        idx_r2 = self.rng.integers(0, len(X_comb), size=N)
        X_r2 = X_comb[idx_r2]

        V = X + Fi[:, None] * (X_pbest - X) + Fi[:, None] * (X_r1 - X_r2)

        # global exploration mix
        p_rand1 = 0.15 * (1.0 - progress) + 0.02
        p_rand2 = 0.05 * (1.0 - progress) + 0.01
        m1 = self.rng.random(N) < p_rand1
        m2 = self.rng.random(N) < p_rand2

        if np.any(m1):
            k = np.sum(m1)
            rA = self.rng.integers(0, N, size=k)
            rB = self.rng.integers(0, len(X_comb), size=k)
            rC = self.rng.integers(0, len(X_comb), size=k)
            V[m1] = X[rA] + Fi[m1, None] * (X_comb[rB] - X_comb[rC])

        if np.any(m2):
            idx = np.where(m2)[0]
            k = len(idx)
            rA = self.rng.integers(0, N, size=k)
            rB = self.rng.integers(0, len(X_comb), size=k)
            rC = self.rng.integers(0, len(X_comb), size=k)
            rD = self.rng.integers(0, len(X_comb), size=k)
            rE = self.rng.integers(0, len(X_comb), size=k)
            V[idx] = X[rA] + Fi[idx, None] * (X_comb[rB] - X_comb[rC]) + Fi[idx, None] * (X_comb[rD] - X_comb[rE])

        # binomial crossover
        mask = self.rng.random((N, self.dim)) < CRi[:, None]
        j_rand = self.rng.integers(0, self.dim, size=N)
        mask[np.arange(N), j_rand] = True
        U = np.where(mask, V, X).astype(np.float32)

        # bounds + polynomial mutation
        U = np.clip(U, self.xl, self.xu).astype(np.float32)

        # stage2 micro-polish (DTLZ1-tail aware)
        if self.stage >= 2 and self.polish_top_frac > 0.0:
            U = self._micro_polish_towards_half(U, parent_F=F, parent_CV=CV, eps=eps, mode=mode)
        eta_m = self._eta_m(progress)
        U = self._polynomial_mutation(U, eta_m=eta_m, prob=1.0 / self.dim)
        U = np.clip(U, self.xl, self.xu).astype(np.float32)

        return U, Fi, CRi

    # -------- archive update (CA/DA/IA) --------

    def _micro_polish_towards_half(self, U, parent_F, parent_CV, eps, mode):
        """Stage-2 local polishing for DTLZ1-like problems: pull tail vars towards 0.5."""
        if U is None or len(U) == 0:
            return U

        # conservative enable: only for DTLZ1-like problems
        prob_name = getattr(self.prob, "name", self.prob.__class__.__name__).lower()
        if ("dtlz1" not in prob_name) and (not getattr(self.prob, "is_dtlz1", False)):
            return U

        N = U.shape[0]
        topk = int(max(1, round(self.polish_top_frac * N)))

        if mode == "regular":
            pen = np.where(parent_CV <= eps, 0.0, 1e6).astype(np.float32) + parent_CV.astype(np.float32)
            score = pen + np.sum(parent_F, axis=1).astype(np.float32)
        else:
            score = np.sum(parent_F, axis=1).astype(np.float32)

        idx = np.argsort(score)[:topk]
        tail = np.arange(self.n_obj - 1, self.dim, dtype=np.int32)
        if tail.size == 0:
            return U

        gamma = float(self.polish_gamma)
        sigma = float(self.polish_sigma)

        noise = self.rng.normal(0.0, sigma, size=(topk, tail.size)).astype(np.float32)
        U[idx[:, None], tail] = U[idx[:, None], tail] + gamma * (0.5 - U[idx[:, None], tail]) + noise
        U[idx[:, None], tail] = np.clip(U[idx[:, None], tail], self.xl[tail], self.xu[tail])
        return U


    def _update_archives(self, X: np.ndarray, F: np.ndarray, CV: np.ndarray, CV_raw: np.ndarray):
        if self.stage == 1:
            feas_mask = CV <= self.eps
        else:
            feas_mask = CV_raw <= self.feas_tol

        if np.any(feas_mask):
            Ff = F[feas_mask]
            fronts = fast_nondominated_sort(Ff)
            nd = np.asarray(fronts[0], dtype=np.int32) if fronts and fronts[0] else np.arange(np.sum(feas_mask), dtype=np.int32)
            Xf = X[feas_mask][nd]
            Ff = F[feas_mask][nd]
            CVf = CV[feas_mask][nd]
            CVf_raw = CV_raw[feas_mask][nd]
            self.CA.merge(Xf, Ff, CVf, CVf_raw)
            self.CA.max_size = self.ca_capacity
            self.CA.truncate_by_niching(self.W, eps=self.eps if self.stage == 1 else self.eps_min, prefer_eps_feasible=True, rng=self.rng)

        # DA: niching, prefer eps-feasible
        self.DA.merge(X, F, CV, CV_raw)
        self.DA.max_size = self.pop_size
        self.DA.truncate_by_niching(self.W, eps=self.eps if self.stage == 1 else self.eps_min,
                                    prefer_eps_feasible=True, rng=self.rng)

        # IA: near-boundary infeasible (raw CV small)
        upper_raw = float(np.quantile(CV_raw, 0.40)) if len(CV_raw) else 0.0
        if self.stage == 1:
            upper_raw = max(upper_raw, float(np.expm1(self.eps) * 3.0))
        else:
            upper_raw = max(upper_raw, 1e-6)

        ia_mask = (CV_raw > 0.0) & (CV_raw <= upper_raw)
        if np.any(ia_mask):
            self.IA.merge(X[ia_mask], F[ia_mask], CV[ia_mask], CV_raw[ia_mask])
            self.IA.max_size = self.pop_size
            self.IA.truncate_by_niching(self.W, eps=self.eps if self.stage == 1 else max(self.eps_min, np.log1p(1e-6)),
                                        prefer_eps_feasible=False, rng=self.rng)
        # stage2: CA crowded -> inject from DA
        self._ca_da_exchange()



    def _ca_da_exchange(self):
        """Stage-2 CA<->DA interaction (TwoArchRH-like).
        If CA is too crowded, inject outer feasible solutions from DA to improve coverage.
        """
        if self.stage < 2:
            return
        if len(self.CA) < 10 or len(self.DA) < 10:
            return

        cd = crowding_distance(self.CA.F)
        cd_f = cd[np.isfinite(cd)]
        if len(cd_f) < 5:
            return
        if float(np.median(cd_f)) >= float(self.ca_crowding_median_threshold):
            return

        feas_mask = self.DA.CV_raw <= self.feas_tol
        if not np.any(feas_mask):
            return

        pool = np.where(feas_mask)[0]
        Fd = self.DA.F[pool]
        Fc = self.CA.F

        def _norm_rows(A):
            n = np.linalg.norm(A, axis=1, keepdims=True)
            return A / np.maximum(n, 1e-12)

        Fd_n = _norm_rows(Fd.astype(np.float64))
        Fc_n = _norm_rows(Fc.astype(np.float64))
        cos = Fd_n @ Fc_n.T
        score = 1.0 - np.max(cos, axis=1)  # larger => more outer

        k = int(max(1, round(self.ca_da_exchange_rate * len(self.CA))))
        # pool may be smaller than k -> clamp to avoid shape mismatch
        k = int(min(k, len(pool)))
        if k <= 0:
            return
        sel = pool[np.argsort(-score)[:k]]

        worst = np.argsort(cd)[:k]  # smallest crowding => most crowded
        self.CA.X[worst] = self.DA.X[sel]
        self.CA.F[worst] = self.DA.F[sel]
        self.CA.CV[worst] = self.DA.CV[sel]
        self.CA.CV_raw[worst] = self.DA.CV_raw[sel]


    # -------- selection --------
    def _select_regular(self, Xcand: np.ndarray, Fcand: np.ndarray, CVcand: np.ndarray, CVcand_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._update_archives(Xcand, Fcand, CVcand, CVcand_raw)

        N = self.pop_size
        eps_use = self.eps if self.stage == 1 else self.eps_min

        n_ca = 0
        if len(self.CA) > 0:
            ca_share = self.stage2_ca_share if self.stage >= 2 else 0.50
            n_ca = int(np.clip(round(ca_share * N), 0, N))
        if n_ca > 0:
            idx_ca = niching_select_by_ref(self.CA.F, self.CA.CV, self.CA.CV_raw, self.W, n_ca,
                                           eps=eps_use, prefer_eps_feasible=True, rng=self.rng)
            X_sel = self.CA.X[idx_ca]
            F_sel = self.CA.F[idx_ca]
            CV_sel = self.CA.CV[idx_ca]
            CV_raw_sel = self.CA.CV_raw[idx_ca]
        else:
            X_sel = np.empty((0, self.dim), dtype=np.float32)
            F_sel = np.empty((0, self.n_obj), dtype=np.float32)
            CV_sel = np.empty((0,), dtype=np.float32)
            CV_raw_sel = np.empty((0,), dtype=np.float32)

        n_rem = N - len(X_sel)
        if n_rem > 0 and len(self.DA) > 0:
            idx_da = niching_select_by_ref(self.DA.F, self.DA.CV, self.DA.CV_raw, self.W, n_rem,
                                           eps=eps_use, prefer_eps_feasible=True, rng=self.rng)
            X_sel = np.vstack([X_sel, self.DA.X[idx_da]]).astype(np.float32)
            F_sel = np.vstack([F_sel, self.DA.F[idx_da]]).astype(np.float32)
            CV_sel = np.hstack([CV_sel, self.DA.CV[idx_da]]).astype(np.float32)
            CV_raw_sel = np.hstack([CV_raw_sel, self.DA.CV_raw[idx_da]]).astype(np.float32)

        if len(X_sel) > N:
            idx = niching_select_by_ref(F_sel, CV_sel, CV_raw_sel, self.W, N, eps=eps_use, prefer_eps_feasible=True, rng=self.rng)
            X_sel, F_sel, CV_sel, CV_raw_sel = X_sel[idx], F_sel[idx], CV_sel[idx], CV_raw_sel[idx]

        return X_sel, F_sel, CV_sel, CV_raw_sel

    def _select_driving(self, Xcand: np.ndarray, Fcand: np.ndarray, CVcand: np.ndarray, CVcand_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Driving population：忽略约束（保持收敛压力），用参考向量 + PBI 做环境选择即可。
        原先先做一次非支配排序再截断，会产生不必要的 O(N^2) Python 开销。
        """
        N = self.pop_size
        CV0 = np.zeros(len(Fcand), dtype=np.float32)
        idx = niching_select_by_ref(Fcand, CV0, CVcand_raw, self.W, N, eps=0.0, prefer_eps_feasible=False, rng=self.rng)
        return Xcand[idx], Fcand[idx], CVcand[idx], CVcand_raw[idx]


    # -------- memory update --------
    def _update_memory(self, mem_F: np.ndarray, mem_CR: np.ndarray, k: int,
                       Fi: np.ndarray, CRi: np.ndarray,
                       parent_CV: np.ndarray, off_CV: np.ndarray,
                       success_mask: np.ndarray) -> int:
        if not np.any(success_mask):
            return k
        idx = np.where(success_mask)[0]
        diff = np.maximum(0.0, parent_CV[idx].astype(np.float64) - off_CV[idx].astype(np.float64))
        w = diff + 1e-6
        w /= np.sum(w)
        scr = CRi[idx].astype(np.float64)
        sf = Fi[idx].astype(np.float64)
        mem_CR[k] = float(np.sum(w * scr))
        mem_F[k] = float(np.sum(w * (sf ** 2)) / (np.sum(w * sf) + 1e-12))
        return (k + 1) % self.H

    # -------- LPSR --------
    def _apply_lpsr(self, progress: float):
        new_pop = int(round(self.n_init + (self.n_min - self.n_init) * progress))
        new_pop = int(np.clip(new_pop, self.n_min, self.n_init))
        if new_pop >= self.pop_size:
            return

        self.pop_size = new_pop
        self.DA.max_size = new_pop
        self.IA.max_size = new_pop
        self.CA.max_size = self.ca_capacity
        self.CA.truncate_by_crowding()
        self.DA.truncate_by_niching(self.W, eps=self.eps if self.stage == 1 else self.eps_min, prefer_eps_feasible=True, rng=self.rng)
        self.IA.truncate_by_niching(self.W, eps=self.eps if self.stage == 1 else max(self.eps_min, np.log1p(1e-6)), prefer_eps_feasible=False, rng=self.rng)

        eps_use = self.eps if self.stage == 1 else self.eps_min
        idx = niching_select_by_ref(self.Fr, self.CVr, self.CVr_raw, self.W, new_pop, eps=eps_use, prefer_eps_feasible=True, rng=self.rng)
        self.Xr, self.Fr, self.CVr, self.CVr_raw = self.Xr[idx], self.Fr[idx], self.CVr[idx], self.CVr_raw[idx]

        idx = niching_select_by_ref(self.Fd, np.zeros(len(self.Fd), dtype=np.float32), self.CVd_raw, self.W, new_pop, eps=0.0, prefer_eps_feasible=False, rng=self.rng)
        self.Xd, self.Fd, self.CVd, self.CVd_raw = self.Xd[idx], self.Fd[idx], self.CVd[idx], self.CVd_raw[idx]

    # -------- main loop --------
    def run(self):
        while self.nfe < self.max_nfe:
            self.gen += 1
            progress = self.nfe / self.max_nfe
            self._update_epsilon(progress)
            eps_use = self.eps if self.stage == 1 else self.eps_min

            # archive pools for mutation
            arch_r = np.vstack([a for a in [self.IA.sampleX(self.pop_size, self.rng), self.DA.sampleX(self.pop_size, self.rng)] if len(a) > 0]).astype(np.float32) \
                if (len(self.IA) > 0 or len(self.DA) > 0) else np.empty((0, self.dim), dtype=np.float32)
            arch_d = np.vstack([a for a in [self.DA.sampleX(self.pop_size, self.rng), self.CA.sampleX(self.pop_size, self.rng)] if len(a) > 0]).astype(np.float32) \
                if (len(self.DA) > 0 or len(self.CA) > 0) else np.empty((0, self.dim), dtype=np.float32)

            # offspring
            Ur, Fi_r, CRi_r = self._de_offspring(self.Xr, self.Fr, self.CVr, self.mem_F_r, self.mem_CR_r, arch_r,
                                                 mode="regular", eps=eps_use, progress=progress)
            Ud, Fi_d, CRi_d = self._de_offspring(self.Xd, self.Fd, self.CVd, self.mem_F_d, self.mem_CR_d, arch_d,
                                                 mode="driving", eps=0.0, progress=progress)

            # Project offspring onto the narrow feasible boundary (DC2-DTLZ1) if available
            if hasattr(self.prob, "repair"):
                Ur = self.prob.repair(Ur, rng=self.rng)
                Ud = self.prob.repair(Ud, rng=self.rng)

            Fr_off, CVr_raw_off, _ = self.prob.evaluate(Ur)
            Fd_off, CVd_raw_off, _ = self.prob.evaluate(Ud)

            CVr_off = self.cv_transform(CVr_raw_off)
            CVd_off = self.cv_transform(CVd_raw_off)

            self.nfe += 2 * self.pop_size

            # --- stage1 early feasibility probes (关键修复) ---
            X_probe = np.empty((0, self.dim), dtype=np.float32)
            F_probe = np.empty((0, self.n_obj), dtype=np.float32)
            CV_probe = np.empty((0,), dtype=np.float32)
            CV_probe_raw = np.empty((0,), dtype=np.float32)

            if self.stage == 1 and self.has_seeder and progress <= self.probe_until_progress:
                n_probe = max(2, int(self.probe_rate * self.pop_size))
                if hasattr(self.prob, "seed_from_reference_vectors"):
                    pick_w = self.rng.choice(len(self.W), size=n_probe, replace=(len(self.W) < n_probe))
                    X_probe = self.prob.seed_from_reference_vectors(self.W[pick_w], self.rng, sigma=self.seed_sigma)
                else:
                    X_probe = self.prob.seed_near_feasible(n_probe, self.rng, sigma=self.seed_sigma)

                F_probe, CV_probe_raw, _ = self.prob.evaluate(X_probe)
                CV_probe = self.cv_transform(CV_probe_raw)
                self.nfe += n_probe

            # --- stage2 PF coverage micro-injection (stabilize IGD) ---
            if self.stage >= 2 and hasattr(self.prob, "seed_from_reference_vectors") and progress <= 0.95:
                n_pf = max(1, int(self.pf_inject_rate * self.pop_size))
                pick_w = self.rng.choice(len(self.W), size=n_pf, replace=(len(self.W) < n_pf))
                X_pf = self.prob.seed_from_reference_vectors(self.W[pick_w], self.rng, sigma=self.seed_sigma)
                F_pf, CV_pf_raw, _ = self.prob.evaluate(X_pf)
                CV_pf = self.cv_transform(CV_pf_raw)
                self.nfe += n_pf

                X_probe = np.vstack([X_probe, X_pf]).astype(np.float32)
                F_probe = np.vstack([F_probe, F_pf]).astype(np.float32)
                CV_probe = np.hstack([CV_probe, CV_pf]).astype(np.float32)
                CV_probe_raw = np.hstack([CV_probe_raw, CV_pf_raw]).astype(np.float32)


# --- DCC cooperation injection ---
            inj_k = max(2, int(0.10 * self.pop_size))

            feas_d_idx = np.where(self.CVd_raw <= 1e-6)[0]
            if len(feas_d_idx) > 0:
                pick = self.rng.choice(feas_d_idx, size=min(inj_k, len(feas_d_idx)), replace=False)
            else:
                pick = niching_select_by_ref(self.Fd, np.zeros(len(self.Fd), dtype=np.float32), self.CVd_raw, self.W,
                                             min(inj_k, len(self.Fd)), eps=0.0, prefer_eps_feasible=False, rng=self.rng)
            X_inj_r = self.Xd[pick]
            F_inj_r = self.Fd[pick]
            CV_inj_r = self.CVd[pick]
            CV_raw_inj_r = self.CVd_raw[pick]

            if len(self.CA) > 0:
                pick = self.rng.choice(len(self.CA), size=min(inj_k, len(self.CA)), replace=False)
                X_inj_d = self.CA.X[pick]
                F_inj_d = self.CA.F[pick]
                CV_inj_d = self.CA.CV[pick]
                CV_raw_inj_d = self.CA.CV_raw[pick]
            else:
                X_inj_d = np.empty((0, self.dim), dtype=np.float32)
                F_inj_d = np.empty((0, self.n_obj), dtype=np.float32)
                CV_inj_d = np.empty((0,), dtype=np.float32)
                CV_raw_inj_d = np.empty((0,), dtype=np.float32)

            # candidate pools (regular includes probes)
            Xr_all = np.vstack([self.Xr, Ur, X_inj_r, X_probe]).astype(np.float32)
            Fr_all = np.vstack([self.Fr, Fr_off, F_inj_r, F_probe]).astype(np.float32)
            CVr_all = np.hstack([self.CVr, CVr_off, CV_inj_r, CV_probe]).astype(np.float32)
            CVr_raw_all = np.hstack([self.CVr_raw, CVr_raw_off, CV_raw_inj_r, CV_probe_raw]).astype(np.float32)

            Xd_all = np.vstack([self.Xd, Ud, X_inj_d]).astype(np.float32)
            Fd_all = np.vstack([self.Fd, Fd_off, F_inj_d]).astype(np.float32)
            CVd_all = np.hstack([self.CVd, CVd_off, CV_inj_d]).astype(np.float32)
            CVd_raw_all = np.hstack([self.CVd_raw, CVd_raw_off, CV_raw_inj_d]).astype(np.float32)

            # env selection
            Xr_next, Fr_next, CVr_next, CVr_raw_next = self._select_regular(Xr_all, Fr_all, CVr_all, CVr_raw_all)
            Xd_next, Fd_next, CVd_next, CVd_raw_next = self._select_driving(Xd_all, Fd_all, CVd_all, CVd_raw_all)

            # memory update
            succ_r = np.zeros(self.pop_size, dtype=bool)
            for i in range(self.pop_size):
                if self.stage == 1:
                    succ_r[i] = weak_constraint_dominates(Fr_off[i], float(CVr_off[i]), self.Fr[i], float(self.CVr[i]), eps_use)
                else:
                    succ_r[i] = cdp_better(Fr_off[i], float(CVr_raw_off[i]), self.Fr[i], float(self.CVr_raw[i]), tol=self.feas_tol)
            self.k_r = self._update_memory(self.mem_F_r, self.mem_CR_r, self.k_r, Fi_r, CRi_r, self.CVr, CVr_off, succ_r)

            succ_d = np.zeros(self.pop_size, dtype=bool)
            for i in range(self.pop_size):
                succ_d[i] = bool(np.all(Fd_off[i] <= self.Fd[i]) and np.any(Fd_off[i] < self.Fd[i]))
            self.k_d = self._update_memory(self.mem_F_d, self.mem_CR_d, self.k_d, Fi_d, CRi_d, self.CVd, CVd_off, succ_d)

            # commit
            self.Xr, self.Fr, self.CVr, self.CVr_raw = Xr_next, Fr_next, CVr_next, CVr_raw_next
            self.Xd, self.Fd, self.CVd, self.CVd_raw = Xd_next, Fd_next, CVd_next, CVd_raw_next

            # LPSR
            self._apply_lpsr(progress)

            # logging
            if self.nfe >= self.next_log or self.nfe >= self.max_nfe:
                self.next_log += self.log_interval

                cv_raw = self.CVr_raw
                min_cv = float(np.min(cv_raw)) if len(cv_raw) else float("inf")
                med_cv = float(np.median(cv_raw)) if len(cv_raw) else float("inf")
                pos = cv_raw[cv_raw > self.feas_tol]
                min_pos_cv = float(np.min(pos)) if pos.size else 0.0
                eps_feas_cnt = int(np.sum(self.CVr <= eps_use))
                strict_cnt = int(np.sum(self.CVr_raw <= self.feas_tol))

                feas_mask = self.CVr_raw <= self.feas_tol
                feas_F = self.Fr[feas_mask]
                if len(feas_F) > 0:
                    fronts = fast_nondominated_sort(feas_F)
                    ndF = feas_F[fronts[0]]
                    igd_val = igd(self.PF_ref, ndF) if self.PF_ref is not None else float("nan")
                    hv, nhv = hypervolume_metrics(ndF, self.hv_ref, seed=self.seed + self.gen)
                else:
                    igd_val, hv, nhv = float("inf"), 0.0, 0.0

                feas_d = int(np.sum(self.CVd_raw <= self.feas_tol))
                self.history.append((self.nfe, igd_val, hv, nhv, float(eps_use), strict_cnt, feas_d, min_cv, med_cv, min_pos_cv))

                print(
                    f"[Gen {self.gen:04d}] NFE={self.nfe:06d} | Pop={self.pop_size:3d} | "
                    f"Stage={self.stage} | eps(log)={eps_use:.2e} | "
                    f"minCV={min_cv:.3e} | medCV={med_cv:.3e} | minPosCV={min_pos_cv:.3e} | epsFeas={eps_feas_cnt:3d} | "
                    f"IGD={igd_val:.4e} | HV={hv:.4e} | "
                    f"Feas(Pr)={strict_cnt:3d} Feas(Pd)={feas_d:3d} | "
                    f"CA/DA/IA=({len(self.CA):3d}/{len(self.DA):3d}/{len(self.IA):3d})"
                )

        self._save_outputs()
        return self.history

    # -------- outputs --------
    def _save_outputs(self):
        hist = np.asarray(self.history, dtype=np.float64)
        header = "nfe,igd,hv,nhv,eps_log,feas_regular,feas_driving,minCVraw,medCVraw,minPosCVraw"
        np.savetxt(self.out_dir / "history.csv", hist, delimiter=",", header=header, comments="")

        # Final ND feasible set: prefer CA strict-feasible ND; fallback to current population strict-feasible ND
        ndF = np.empty((0, self.n_obj), dtype=np.float32)

        if len(self.CA) > 0:
            ca_feas = self.CA.CV_raw <= self.feas_tol
            if np.any(ca_feas):
                F_ca = self.CA.F[ca_feas]
                # 若可行解过多，先用 _nondominated_mask 快速筛一遍再排序（避免 O(N^2) 过慢）
                if len(F_ca) > 2000:
                    mask = _nondominated_mask(F_ca)
                    F_ca = F_ca[mask]
                fronts = fast_nondominated_sort(F_ca)
                nd_idx = fronts[0] if (fronts and len(fronts[0]) > 0) else list(range(len(F_ca)))
                ndF = F_ca[nd_idx].astype(np.float32)

        if ndF.shape[0] == 0:
            feas_mask = self.CVr_raw <= self.feas_tol
            if np.any(feas_mask):
                F_feas = self.Fr[feas_mask]
                fronts = fast_nondominated_sort(F_feas)
                nd_idx = fronts[0] if (fronts and len(fronts[0]) > 0) else list(range(len(F_feas)))
                ndF = F_feas[nd_idx].astype(np.float32)

        np.savetxt(self.out_dir / "final_nd_feasible_F.csv", ndF, delimiter=",")

        if self._mpl_ok and len(self.history) > 1:
            import matplotlib
            matplotlib.use("Agg")  # 确保非交互后端（多次运行时防止 hang）
            import matplotlib.pyplot as plt

            plt.close("all")  # 清理历次运行积累的 figure 对象，防止内存泄漏/hang

            nfe = hist[:, 0]
            igd_v = hist[:, 1]
            hv_v = hist[:, 2]
            eps_v = hist[:, 4]
            mincv = hist[:, 7]
            medcv = hist[:, 8] if hist.shape[1] > 8 else mincv
            minpos = hist[:, 9] if hist.shape[1] > 9 else mincv

            plt.figure(figsize=(12, 4))
            plt.subplot(1, 3, 1)
            plt.plot(nfe, np.maximum(igd_v, 1e-16))
            plt.yscale("log")
            plt.grid(True, alpha=0.3)
            plt.title("IGD (log)")
            plt.xlabel("NFE")

            plt.subplot(1, 3, 2)
            plt.plot(nfe, hv_v)
            plt.grid(True, alpha=0.3)
            plt.title("HV")
            plt.xlabel("NFE")

            plt.subplot(1, 3, 3)
            y = medcv
            # min(CV_raw) 一旦出现可行解就会恒为 0，log 下不可见；因此默认画 median(CV_raw)
            if np.all(y <= 0):
                # 若 median 也为 0（超过半数个体可行），则改画“最小正 CV_raw”（不可行个体中离边界最近者）
                y = minpos
            if np.all(y <= 0):
                plt.plot(nfe, y)
                plt.text(0.03, 0.9, "all CV_raw <= 0", transform=plt.gca().transAxes)
            else:
                plt.plot(nfe, np.maximum(y, 1e-16))
                plt.yscale("log")
            plt.grid(True, alpha=0.3)
            plt.title("median/minPos CV_raw")
            plt.xlabel("NFE")

            plt.tight_layout()
            plt.savefig(self.out_dir / "metrics.png", dpi=150)
            plt.close()


# =============================================================================
# Example run
# =============================================================================
def main():
    prob = DC2_DTLZ1(dim=10, n_obj=3, band=1e-3)
    opt = Integrated_CMOEA_Optimizer(
        prob,
        max_nfe=160000,
        seed=1,
        pop_init=320,
        pop_min=320,
        H=22,
        stage2_ratio=0.40,
        stage2_ca_share=0.70,
        eta_m_stage1=15.0,
        eta_m_stage2=40.0,
        log_interval=2000,
        out_dir="./output_integrated_cmoea_v2",
        enable_plots=True,
        init_seed_trials_factor=10,
        probe_rate=0.40,
        probe_until_progress=0.35,
        seed_sigma=8e-4,
        pf_inject_rate=0.08,
    )
    opt.run()
    print("Finished. Outputs written to:", Path("./output_integrated_cmoea_v2").resolve())


if __name__ == "__main__":
    main()