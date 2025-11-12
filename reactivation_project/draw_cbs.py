import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============ 1. 读取数据 ============
df = pd.read_csv("/home/wyq/reactivation_project/outputs/cbs1.csv")   # 路径自己改

# 如果你的列名不是这两个，在这里改：
col_cue = "cue"
col_cbs = "cbs"   # 或 "cbs_pp" 之类

# 取 Top-K（例如 30 个），并按 CBS 从大到小排序
TOP_K = 30
df_top = df.sort_values(col_cbs, ascending=False).head(TOP_K).copy()

# ============ 2. 准备渐变颜色 ============
# 我们让 bar 从长到短颜色逐渐变浅
n = len(df_top)
# 生成 [0,1] 上均匀的 n 个点，这里用从 1→0.3 的反向渐变，让最长的颜色最深
color_values = np.linspace(0.8, 0.2, n)

# 选择一个 colormap，比如 Blues（你也可以换成 'viridis', 'plasma' 等）
cmap = plt.cm.Blues
colors = cmap(color_values)

# ============ 3. 画横向柱状图 ============
fig, ax = plt.subplots(figsize=(12, 6))

ax.barh(
    df_top[col_cue],
    df_top[col_cbs],
    color=colors,
)

# 让最大的在最上面
ax.invert_yaxis()

ax.set_xlabel("Cue Bias Score (Δ positive probability)", fontsize=12)
ax.set_title("Top CBS by Cue", fontsize=14)

# 适当留白，防止文字被裁掉
plt.tight_layout()
plt.show()
plt.savefig("top_cbs.png", dpi=300, bbox_inches="tight")

