
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# 1) Load feasible non-dominated solutions (objectives)
data = pd.read_csv('final_nd_feasible_F.csv', header=None)
F = data.values

# 2) Theoretical PF for DC2-DTLZ1: f1 + f2 + f3 = 0.5
def generate_reference_pf(n=40):
    pts = []
    grid = np.linspace(0, 0.5, n)
    for i in grid:
        for j in np.linspace(0, 0.5 - i, n):
            k = 0.5 - i - j
            pts.append([i, j, k])
    return np.asarray(pts, float)

ref_pf = generate_reference_pf()

# 3) Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(ref_pf[:, 0], ref_pf[:, 1], ref_pf[:, 2],
           c='lightgray', alpha=0.25, s=6,
           label='Theoretical PF (f1+f2+f3=0.5)')

ax.scatter(F[:, 0], F[:, 1], F[:, 2],
           c='crimson', s=40, edgecolors='white', linewidth=0.6,
           alpha=0.95, label='Our Integrated-CMOEA')

# ---- Make axes / grid clearly visible ----
ax.view_init(elev=28, azim=45)

ax.set_xlabel(r'$f_1$', fontsize=14, labelpad=10)
ax.set_ylabel(r'$f_2$', fontsize=14, labelpad=10)
ax.set_zlabel(r'$f_3$', fontsize=14, labelpad=10)

ax.set_title('Final Pareto Front Distribution (DC2-DTLZ1)',
             fontsize=16, fontweight='bold', pad=16)

ax.set_xlim(0, 0.6)
ax.set_ylim(0, 0.6)
ax.set_zlim(0, 0.6)

# Tick labels & ticks
ax.tick_params(axis='both', which='major', labelsize=12, width=2, colors='black')
ax.tick_params(axis='z', which='major', labelsize=12, width=2, colors='black')

# Grid lines (3D uses _axinfo)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis._axinfo["grid"]["linewidth"] = 1.2
    axis._axinfo["grid"]["linestyle"] = "-"
    axis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.5)

# Axis line width (compat across mpl versions)
try:
    ax.xaxis.line.set_linewidth(2.2)
    ax.yaxis.line.set_linewidth(2.2)
    ax.zaxis.line.set_linewidth(2.2)
    ax.xaxis.line.set_color('black')
    ax.yaxis.line.set_color('black')
    ax.zaxis.line.set_color('black')
except Exception:
    pass

# Pane edges (make box visible)
try:
    ax.xaxis.pane.set_edgecolor('black')
    ax.yaxis.pane.set_edgecolor('black')
    ax.zaxis.pane.set_edgecolor('black')
    ax.xaxis.pane.set_alpha(0.08)
    ax.yaxis.pane.set_alpha(0.08)
    ax.zaxis.pane.set_alpha(0.08)
except Exception:
    pass

# Keep aspect reasonable
try:
    ax.set_box_aspect((1, 1, 1))
except Exception:
    pass

ax.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('Pareto_Front_3D_clear_axes.png', dpi=300)
plt.show()
