import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. 加载算法求得的可行非支配解
data = pd.read_csv('final_nd_feasible_F.csv', header=None)
F = data.values

# 2. 生成 DC2-DTLZ1 的理论参考面 (sum = 0.5)
def generate_reference_pf(n_points=500):
    points = []
    for i in np.linspace(0, 0.5, 40):
        for j in np.linspace(0, 0.5 - i, 40):
            k = 0.5 - i - j
            points.append([i, j, k])
    return np.array(points)

ref_pf = generate_reference_pf()

# 3. 开始绘图
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# --- 让坐标轴/刻度/网格更清晰：全局风格（可选，但建议） ---
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 2.0

# 绘制理论 PF（更淡一点，避免遮挡轴线/网格）
ax.scatter(ref_pf[:, 0], ref_pf[:, 1], ref_pf[:, 2],
           c='gold', alpha=0.25, s=4,
           label='Theoretical PF (f1+f2+f3=0.5)')

# 绘制算法求得的解
ax.scatter(F[:, 0], F[:, 1], F[:, 2],
           c='crimson', s=40, edgecolors='white', linewidth=0.5,
           alpha=0.95, label='Our Integrated-CMOEA')

# 4. 视角与标签
ax.view_init(elev=30, azim=45)
ax.set_xlabel('$f_1$', fontsize=14, labelpad=10)
ax.set_ylabel('$f_2$', fontsize=14, labelpad=10)
ax.set_zlabel('$f_3$', fontsize=14, labelpad=10)
ax.set_title('Final Pareto Front Distribution (DC2-DTLZ1)',
             fontsize=16, fontweight='bold', pad=12)

# 坐标轴范围
ax.set_xlim([0, 0.6])
ax.set_ylim([0, 0.6])
ax.set_zlim([0, 0.6])

# ------------------ 核心：增强 3D 坐标轴可见性 ------------------
# 1) 轴线加粗加黑 + 刻度加粗加黑
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    # 轴线（3D 的轴线对象在 axis.line 上）
    axis.line.set_color('black')
    axis.line.set_linewidth(2.2)

ax.tick_params(axis='both', which='major',
               labelsize=12, width=1.8, length=7, colors='black')
ax.tick_params(axis='z', which='major',
               labelsize=12, width=1.8, length=7, colors='black')

# 2) pane 背景设为透明，避免灰色背景让轴线不明显
#    不同 matplotlib 版本 API 略有差异，这里用兼容写法
try:
    ax.xaxis.pane.set_facecolor((1, 1, 1, 0.0))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 0.0))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 0.0))
    ax.xaxis.pane.set_edgecolor('black')
    ax.yaxis.pane.set_edgecolor('black')
    ax.zaxis.pane.set_edgecolor('black')
except Exception:
    # 旧版兜底
    ax.w_xaxis.set_pane_color((1, 1, 1, 0.0))
    ax.w_yaxis.set_pane_color((1, 1, 1, 0.0))
    ax.w_zaxis.set_pane_color((1, 1, 1, 0.0))

# 3) 加深网格线（3D 网格由 _axinfo 控制）
ax.grid(True)
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    a._axinfo["grid"]["color"] = (0, 0, 0, 0.25)  # 黑色+透明度
    a._axinfo["grid"]["linewidth"] = 0.9
    a._axinfo["grid"]["linestyle"] = "-"

# 图例更清晰
leg = ax.legend(loc='upper right', frameon=True)
leg.get_frame().set_edgecolor('black')
leg.get_frame().set_linewidth(1.2)
leg.get_frame().set_alpha(0.9)

plt.tight_layout()
plt.savefig('Pareto_Front_3D.png', dpi=300)
plt.show()
