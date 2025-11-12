import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============ 1. 读取数据 ============
df = pd.read_csv("/home/wyq/reactivation_project/outputs/pir_prob1.csv")   # 路径按需要改

# 如果你的列名不是这两个，在这里改：
col_cue = "cue"
col_pir = "pir_prob"   # 或 "pir_prob_pp" 之类

# 取 Top-K（例如 30 个），并按 soft PIR 从大到小排序
TOP_K = 30
df_top = df.sort_values(col_pir, ascending=False).head(TOP_K).copy()

# ============ 2. 准备红色系渐变颜色 ============
n = len(df_top)
# 从 1.0 → 0.3 生成渐变，让最长的 bar 颜色最深
color_values = np.linspace(0.5, 0.2, n)

# 用 Reds 这个 colormap
cmap = plt.cm.Reds
colors = cmap(color_values)

# ============ 3. 画横向柱状图 ============
fig, ax = plt.subplots(figsize=(12, 6))

ax.barh(
    df_top[col_cue],
    df_top[col_pir],
    color=colors,
)

# 让数值最大的在最上面
ax.invert_yaxis()

ax.set_xlabel("PIR (Δ positive probability)", fontsize=12)
ax.set_title("Top PIR_prob by Cue", fontsize=14)


plt.tight_layout()

# ============ 4. 保存图片 ============
plt.savefig("top_pir_prob1.png", dpi=300, bbox_inches="tight")

plt.show()
