import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# 读取数据
data = pd.read_csv('history.csv')
data['igd'] = pd.to_numeric(data['igd'], errors='coerce')

# 设置学术风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 图 A: 收敛过程 (IGD & HV)
color = 'tab:red'
ax1.set_xlabel('NFE (Number of Function Evaluations)')
ax1.set_ylabel('IGD (Lower is better)', color=color)
ax1.plot(data['nfe'], data['igd'], color=color, linewidth=2, label='IGD')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_yscale('log')

ax1_2 = ax1.twinx()
color = 'tab:blue'
ax1_2.set_ylabel('Hypervolume (Higher is better)', color=color)
ax1_2.plot(data['nfe'], data['hv'], color=color, linestyle='--', linewidth=2, label='HV')
ax1_2.tick_params(axis='y', labelcolor=color)
ax1.set_title('A: Convergence Profiles on DC2-DTLZ1', fontweight='bold')

# 图 B: 约束处理动态 (Epsilon & Feasibility)
color = 'tab:green'
ax2.set_xlabel('NFE')
ax2.set_ylabel('log10(Epsilon)', color=color)
ax2.plot(data['nfe'], np.log10(data['eps_log'] + 1e-12), color=color, linewidth=1.5)
ax2.tick_params(axis='y', labelcolor=color)

ax2_2 = ax2.twinx()
color = 'black'
ax2_2.set_ylabel('Feasible Solutions Count', color=color)
ax2_2.fill_between(data['nfe'], data['feas_regular'], color='gray', alpha=0.3, label='Feasible Pop')
ax2_2.set_ylim(0, 200)
ax2.set_title('B: Constraint Relaxation & Feasibility Recovery', fontweight='bold')

plt.tight_layout()
plt.savefig('optimization_report.png', dpi=300)
plt.show()