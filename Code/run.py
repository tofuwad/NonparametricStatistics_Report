# # 老忠实泉完整数据分析（含高级分析）
# ## 包含：描述统计、聚类（KMeans/GMM/HMM）、回归诊断、滚动预测、状态解释、因果发现扩展、可解释性

# %%
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import gaussian_kde, norm, kruskal
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.feature_selection import mutual_info_regression
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests, acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson

# 中文与路径
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# HMM
try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("警告: hmmlearn 未安装，将使用 statsmodels MarkovRegression (状态数固定为2)")

# 可选解释性库
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("警告: shap 未安装，SHAP 可解释性分析将跳过")

try:
    from pgmpy.estimators import HillClimbSearch, BicScore
    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False
    print("警告: pgmpy 未安装，贝叶斯网络学习将跳过")

SEED = 42
np.random.seed(SEED)

data_path = 'Data/faithful.csv'
output_dir = 'Output'
os.makedirs(output_dir, exist_ok=True)

# 读取数据
df = pd.read_csv(data_path)
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("=" * 70)
print("老忠实泉数据分析（完整版）")
print(f"样本量: {len(df)}")
print("=" * 70)
print(df.describe().round(3))
print(f"\nPearson 相关系数: {df['eruptions'].corr(df['waiting']):.4f}")

# =============================================================================
# 2. 单变量分布（直方图 + KDE）—— 图1
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, col, color in zip(axes, ['eruptions', 'waiting'], ['coral', 'lightgreen']):
    ax.hist(df[col], bins=30, color=color, edgecolor='black', alpha=0.8, density=True)
    kde = gaussian_kde(df[col])
    xr = np.linspace(df[col].min(), df[col].max(), 200)
    ax.plot(xr, kde(xr), 'b-', linewidth=2, label='KDE')
    ax.set_title(f'{col} 分布')
    ax.set_xlabel(col)
    ax.set_ylabel('密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'univariate_dist.png'), dpi=150)
plt.close()

# =============================================================================
# 3. 散点图 + 线性回归 —— 图2
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))
sns.scatterplot(data=df, x='waiting', y='eruptions', alpha=0.7, s=80, color='steelblue')
lr = LinearRegression().fit(df[['waiting']], df['eruptions'])
x_line = np.linspace(df['waiting'].min(), df['waiting'].max(), 200).reshape(-1, 1)
ax.plot(x_line, lr.predict(x_line), 'r-', linewidth=2.5,
        label=f'eruptions = {lr.coef_[0]:.3f}*waiting + {lr.intercept_:.3f}')
ax.set_title('喷发时长 vs 等待时间')
ax.set_xlabel('等待时间 (分钟)')
ax.set_ylabel('喷发时长 (分钟)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'scatter.png'), dpi=150)
plt.close()

# =============================================================================
# 4. KMeans 自动选择最优 k（轮廓系数，k=2~10）—— 图3（肘部+轮廓）
# =============================================================================
k_range = range(2, 11)
sil_scores = []
inertias = []
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = kmeans.fit_predict(df[['eruptions', 'waiting']])
    inertias.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(df[['eruptions', 'waiting']], labels))

optimal_k = k_range[np.argmax(sil_scores)]
print(f"\nKMeans 轮廓系数选择最优 k = {optimal_k} (轮廓系数 = {max(sil_scores):.4f})")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].plot(k_range, inertias, 'bo-')
axes[0].axvline(x=optimal_k, color='red', linestyle='--', label=f'最优 k={optimal_k}')
axes[0].set_xlabel('聚类数 k')
axes[0].set_ylabel('簇内离差平方和')
axes[0].set_title('肘部图')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(k_range, sil_scores, 'go-')
axes[1].axvline(x=optimal_k, color='red', linestyle='--', label=f'最优 k={optimal_k}')
axes[1].set_xlabel('聚类数 k')
axes[1].set_ylabel('平均轮廓系数')
axes[1].set_title('轮廓系数法')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'kmeans_selection.png'), dpi=150)
plt.close()

# 使用最优 k 进行最终聚类
kmeans_final = KMeans(n_clusters=optimal_k, random_state=SEED, n_init=10)
df['cluster'] = kmeans_final.fit_predict(df[['eruptions', 'waiting']])
centers = kmeans_final.cluster_centers_

if optimal_k == 2:
    if centers[0, 0] > centers[1, 0]:
        df['regime_kmeans'] = df['cluster'].map({0: '长喷发组', 1: '短喷发组'})
    else:
        df['regime_kmeans'] = df['cluster'].map({0: '短喷发组', 1: '长喷发组'})
else:
    order = np.argsort(centers[:, 0])
    name_map = {old: f'组{idx+1}' for idx, old in enumerate(order)}
    df['regime_kmeans'] = df['cluster'].map(name_map)

print("KMeans 聚类结果:\n", df['regime_kmeans'].value_counts())

# 聚类结果可视化（散点图 + 等待时间分布）—— 图4
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
palette = sns.color_palette("husl", optimal_k)
for i, (cid, color) in enumerate(zip(sorted(df['cluster'].unique()), palette)):
    cdata = df[df['cluster'] == cid]
    label = cdata['regime_kmeans'].iloc[0]
    axes[0].scatter(cdata['waiting'], cdata['eruptions'],
                    c=[color], label=f'{label} (n={len(cdata)})',
                    alpha=0.7, s=80, edgecolors='black')
axes[0].scatter(centers[:, 1], centers[:, 0], c='black', marker='X', s=200, label='聚类中心')
axes[0].set_xlabel('等待时间')
axes[0].set_ylabel('喷发时长')
axes[0].set_title(f'K-Means 聚类 (k={optimal_k})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

for i, (cid, color) in enumerate(zip(sorted(df['cluster'].unique()), palette)):
    cdata = df[df['cluster'] == cid]
    label = cdata['regime_kmeans'].iloc[0]
    axes[1].hist(cdata['waiting'], bins=20, alpha=0.5, color=color, density=True,
                 label=f'{label}: μ={cdata["waiting"].mean():.1f}')
axes[1].set_xlabel('等待时间')
axes[1].set_ylabel('密度')
axes[1].set_title('不同组别的等待时间分布')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'clustering.png'), dpi=150)
plt.close()

# =============================================================================
# 5. 线性模型残差与时序交叉验证 —— 图5
# =============================================================================
X_full, y_full = df[['waiting']].values, df['eruptions'].values
model_full = LinearRegression().fit(X_full, y_full)
residuals = y_full - model_full.predict(X_full)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(model_full.predict(X_full), residuals, alpha=0.6, color='steelblue')
axes[0].axhline(y=0, color='red', linestyle='--')
axes[0].set_xlabel('拟合值')
axes[0].set_ylabel('残差')
axes[0].set_title('残差 vs 拟合值')
axes[0].grid(True, alpha=0.3)

tscv = TimeSeriesSplit(n_splits=10)
cv_scores = []
for train_idx, test_idx in tscv.split(X_full):
    X_tr, X_te = X_full[train_idx], X_full[test_idx]
    y_tr, y_te = y_full[train_idx], y_full[test_idx]
    m = LinearRegression().fit(X_tr, y_tr)
    cv_scores.append(m.score(X_te, y_te))

axes[1].boxplot([cv_scores], tick_labels=['线性模型 (时序10折CV)'], patch_artist=True,
                boxprops=dict(facecolor='lightblue'))
axes[1].scatter([1] * len(cv_scores), cv_scores, color='red', alpha=0.6, s=60)
axes[1].axhline(y=np.mean(cv_scores), color='blue', linestyle='--',
                label=f'平均R²={np.mean(cv_scores):.4f}')
axes[1].set_ylabel('R²')
axes[1].set_title('交叉验证结果')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'residuals_cv.png'), dpi=150)
plt.close()

print(f"时序10折交叉验证平均R² = {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")

# =============================================================================
# 6. 正态性检验与 Q-Q 图 —— 图6
# =============================================================================
print("\n=== Shapiro-Wilk 正态性检验 ===")
for col in ['eruptions', 'waiting']:
    w_stat, p_val = stats.shapiro(df[col])
    print(f"{col}: W={w_stat:.4f}, p-value={p_val:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
stats.probplot(df['eruptions'], dist="norm", plot=axes[0])
axes[0].set_title('Q-Q: 喷发时长')
stats.probplot(df['waiting'], dist="norm", plot=axes[1])
axes[1].set_title('Q-Q: 等待时间')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'qqplot.png'), dpi=150)
plt.close()

# =============================================================================
# 7. 自相关函数 (ACF) —— 图7
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
maxlags = 20
for ax, col, title in zip(axes, ['eruptions', 'waiting'], ['喷发时长 ACF', '等待时间 ACF']):
    acf_vals, conf_int = acf(df[col].values, nlags=maxlags, alpha=0.05, fft=True)
    lags = np.arange(len(acf_vals))
    ax.bar(lags, acf_vals, color='steelblue', alpha=0.8)
    ax.fill_between(lags, conf_int[:, 0], conf_int[:, 1], color='red', alpha=0.2, label='95% 置信区间')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('滞后')
    ax.set_ylabel('自相关系数')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'acf.png'), dpi=150)
plt.close()

# =============================================================================
# 8. 高斯混合模型 (GMM) 自动选择分量数（BIC）—— 图8
# =============================================================================
n_comp_range = range(1, 7)
bics_gmm = []
for n in n_comp_range:
    gmm = GaussianMixture(n_components=n, random_state=SEED, covariance_type='full')
    gmm.fit(df[['eruptions', 'waiting']])
    bics_gmm.append(gmm.bic(df[['eruptions', 'waiting']]))
best_n_gmm = n_comp_range[np.argmin(bics_gmm)]
print(f"\nGMM BIC 选择最优分量数 = {best_n_gmm} (最小BIC = {min(bics_gmm):.2f})")

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(n_comp_range, bics_gmm, 'ro-')
ax.axvline(x=best_n_gmm, color='blue', linestyle='--', label=f'最优分量数={best_n_gmm}')
ax.set_xlabel('分量数')
ax.set_ylabel('BIC')
ax.set_title('GMM 模型选择 (BIC)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'gmm_bic.png'), dpi=150)
plt.close()

# 用最优分量数拟合 GMM 并可视化分布 —— 图9
gmm_best = GaussianMixture(n_components=best_n_gmm, random_state=SEED, covariance_type='full')
gmm_best.fit(df[['eruptions', 'waiting']])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, col, color in zip(axes, ['eruptions', 'waiting'], ['coral', 'lightgreen']):
    gmm_uni = GaussianMixture(n_components=best_n_gmm, random_state=SEED, covariance_type='full')
    gmm_uni.fit(df[[col]])
    w = gmm_uni.weights_
    m = gmm_uni.means_.flatten()
    c = gmm_uni.covariances_.flatten()
    ax.hist(df[col], bins=30, density=True, alpha=0.5, color=color, edgecolor='black')
    xr = np.linspace(df[col].min(), df[col].max(), 500)
    total = np.zeros_like(xr)
    for wi, mi, ci in zip(w, m, c):
        pdf = wi * norm.pdf(xr, mi, np.sqrt(ci))
        total += pdf
        ax.plot(xr, pdf, '--', linewidth=2, label=f'成分: μ={mi:.2f}, σ={np.sqrt(ci):.2f}')
    ax.plot(xr, total, 'b-', linewidth=2.5, label='混合分布')
    ax.set_title(f'GMM (k={best_n_gmm}): {col}')
    ax.set_xlabel(col)
    ax.set_ylabel('密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'gmm_fit.png'), dpi=150)
plt.close()

# =============================================================================
# 9. 隐马尔可夫模型 (HMM) 自动选择状态数（BIC）—— 图10
# =============================================================================
X_hmm = df[['eruptions', 'waiting']].values

if HMM_AVAILABLE:
    max_states = 5
    bics_hmm = []
    models_hmm = []
    n_samples = len(df)
    n_features = 2

    for n_states in range(1, max_states + 1):
        hmm = GaussianHMM(n_components=n_states, covariance_type='full',
                          random_state=SEED, n_iter=100)
        hmm.fit(X_hmm)
        log_lik = hmm.score(X_hmm)
        n_params = (n_states * (n_states - 1) +
                    n_states * n_features +
                    n_states * n_features * (n_features + 1) // 2)
        bic = -2 * log_lik + n_params * np.log(n_samples)
        bics_hmm.append(bic)
        models_hmm.append(hmm)

    best_n_hmm = np.argmin(bics_hmm) + 1
    print(f"\nHMM BIC 选择最优状态数 = {best_n_hmm} (最小BIC = {min(bics_hmm):.2f})")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(range(1, max_states + 1), bics_hmm, 'mo-')
    ax.axvline(x=best_n_hmm, color='blue', linestyle='--', label=f'最优状态数={best_n_hmm}')
    ax.set_xlabel('状态数')
    ax.set_ylabel('BIC')
    ax.set_title('HMM 模型选择 (BIC)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hmm_bic.png'), dpi=150)
    plt.close()

    # 使用最优状态数重新拟合 HMM（用于后续在线状态推断的基础模型参数，但实际滚动中会重新拟合）
    hmm_global = GaussianHMM(n_components=best_n_hmm, covariance_type='full',
                             random_state=SEED, n_iter=100)
    hmm_global.fit(X_hmm)
    means_global = hmm_global.means_
    # 为便于状态命名，按喷发时长均值排序
    order_global = np.argsort(means_global[:, 0])
    state_name_map = {old: f'状态{idx+1}' for idx, old in enumerate(order_global)}
    # 为整个数据集分配一次状态（仅用于展示，不用于滚动预测）
    states_full = hmm_global.predict(X_hmm)
    df['hmm_state_global'] = [state_name_map[s] for s in states_full]
    print("\nHMM 全局状态分布 (仅供展示):")
    print(df['hmm_state_global'].value_counts())
    print("\n状态转移概率矩阵 (全局):")
    print(hmm_global.transmat_.round(4))

    # 可视化全局 HMM 结果（两张图，每图2子图）
    # 图11: 散点图 + 转移概率热力图
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]
    palette_hmm = sns.color_palette("husl", best_n_hmm)
    for i, (state, color) in enumerate(zip(sorted(df['hmm_state_global'].unique()), palette_hmm)):
        mask = df['hmm_state_global'] == state
        ax.scatter(df.loc[mask, 'waiting'], df.loc[mask, 'eruptions'],
                   c=[color], label=state, alpha=0.7, s=80, edgecolors='black')
    ax.set_xlabel('等待时间')
    ax.set_ylabel('喷发时长')
    ax.set_title(f'HMM 隐状态分配 (全局解码, 状态数={best_n_hmm})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    trans_mat = hmm_global.transmat_
    im = ax.imshow(trans_mat, cmap='Blues', vmin=0, vmax=1)
    for i in range(best_n_hmm):
        for j in range(best_n_hmm):
            ax.text(j, i, f'{trans_mat[i, j]:.3f}', ha='center', va='center',
                    fontsize=10, fontweight='bold')
    ax.set_xticks(range(best_n_hmm))
    ax.set_yticks(range(best_n_hmm))
    ax.set_xticklabels([f'状态{i+1}' for i in range(best_n_hmm)])
    ax.set_yticklabels([f'状态{i+1}' for i in range(best_n_hmm)])
    ax.set_title('状态转移概率矩阵')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hmm_scatter_transmat.png'), dpi=150)
    plt.close()

    # 图12: 状态序列 + 各状态等待时间分布
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]
    ax.fill_between(df.index, 0, df['hmm_state_global'].map({f'状态{i+1}': i for i in range(best_n_hmm)}),
                    alpha=0.6, color='steelblue', step='mid')
    ax.set_xlabel('观测序号 (t)')
    ax.set_ylabel('隐状态编号')
    ax.set_title('HMM 隐状态序列 (全局解码)')
    ax.set_ylim(-0.1, best_n_hmm - 0.9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for state in sorted(df['hmm_state_global'].unique()):
        mask = df['hmm_state_global'] == state
        data = df.loc[mask, 'waiting']
        ax.hist(data, bins=20, alpha=0.6, density=True,
                label=f'{state}: μ={data.mean():.1f}, σ={data.std():.1f}')
    ax.set_xlabel('等待时间')
    ax.set_ylabel('密度')
    ax.set_title('各状态下的等待时间分布')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hmm_series_dist.png'), dpi=150)
    plt.close()

    # =========================================================================
    # 方向2：状态空间的深层解释与验证（紧接 HMM 分析之后）
    # =========================================================================
    print("\n" + "=" * 70)
    print("方向2：状态空间的深层解释与验证")
    print("=" * 70)
    # 使用已拟合的 hmm_global 进行状态解释
    means = hmm_global.means_[:, 0]
    order = np.argsort(means)
    state_names = ['短喷发组', '中喷发组', '长喷发组'][:best_n_hmm]
    if best_n_hmm < 3:
        state_names = [f'状态{i+1}' for i in range(best_n_hmm)]
    state_mapping = {old: state_names[idx] for idx, old in enumerate(order)}
    df['state_label'] = [state_mapping[s] for s in states_full]

    # 统计描述
    print("\n各状态统计描述 (按喷发时长排序):")
    for label in state_names:
        sub = df[df['state_label'] == label]
        if len(sub) == 0:
            continue
        print(f"{label} (n={len(sub)})")
        print(f"  喷发时长: mean={sub['eruptions'].mean():.2f}, std={sub['eruptions'].std():.2f}")
        print(f"  等待时间: mean={sub['waiting'].mean():.2f}, std={sub['waiting'].std():.2f}")

    # Kruskal-Wallis 检验
    groups = [df[df['state_label'] == label]['eruptions'].values for label in state_names if len(df[df['state_label'] == label]) > 0]
    if len(groups) >= 2:
        h_stat, p_val = kruskal(*groups)
        print(f"\nKruskal-Wallis 检验 (喷发时长): H={h_stat:.4f}, p={p_val:.2e}")

    # 状态停留时间分布
    print("\n状态停留时间分布 (单位：次观测):")
    for state_idx, label in enumerate(state_names):
        runs = []
        cnt = 0
        for s in states_full:
            if s == state_idx:
                cnt += 1
            else:
                if cnt > 0:
                    runs.append(cnt)
                    cnt = 0
        if cnt > 0:
            runs.append(cnt)
        if runs:
            print(f"  {label}: mean={np.mean(runs):.2f}, median={np.median(runs):.0f}, max={max(runs)}")
        else:
            print(f"  {label}: 无持续段")

    # 补充一张状态停留时间直方图（可选）
    fig, ax = plt.subplots(figsize=(10, 5))
    state_codes = df['state_label'].map({name: i for i, name in enumerate(state_names)})
    ax.fill_between(df.index, 0, state_codes, alpha=0.6, step='mid', color='steelblue')
    ax.set_ylim(-0.1, best_n_hmm - 0.9)
    ax.set_yticks(range(best_n_hmm))
    ax.set_yticklabels(state_names)
    ax.set_title("HMM 隐状态序列 (全局解码) - 含语义标签")
    ax.set_xlabel("观测序号")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'state_sequence_labeled.png'), dpi=150)
    plt.close()
    print("已保存: state_sequence_labeled.png")

else:
    # fallback when hmmlearn not available
    print("\n hmmlearn 不可用，使用 statsmodels MarkovRegression (固定2状态)")
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    markov_model = MarkovRegression(df['eruptions'], k_regimes=2, trend='c',
                                    switching_variance=True)
    markov_result = markov_model.fit()
    hidden_states = (markov_result.smoothed_marginal_probabilities[:, 0] > 0.5).astype(int)
    trans_mat = np.zeros((2, 2))
    p00 = 1 / (1 + np.exp(-markov_result.params['p[0->0]'])) if 'p[0->0]' in markov_result.params else 0.85
    p11 = 1 / (1 + np.exp(-markov_result.params['p[1->1]'])) if 'p[1->1]' in markov_result.params else 0.85
    trans_mat[0, 0] = p00
    trans_mat[0, 1] = 1 - p00
    trans_mat[1, 1] = p11
    trans_mat[1, 0] = 1 - p11
    regime_means = [markov_result.params['const[0]'], markov_result.params['const[1]']]
    if regime_means[0] > regime_means[1]:
        state_map = {0: '长喷发组', 1: '短喷发组'}
        state_map_num = {0: 1, 1: 0}
    else:
        state_map = {0: '短喷发组', 1: '长喷发组'}
        state_map_num = {0: 0, 1: 1}
    df['hmm_state_global'] = [state_map[s] for s in hidden_states]
    best_n_hmm = 2
    print("使用 statsmodels.MarkovRegression，状态数=2")
    # 方向2的简化版本（略）

# =============================================================================
# 10. 统计检验与模型诊断
# =============================================================================
print("\n" + "=" * 70)
print("统计检验与模型诊断")
print("=" * 70)

print("\n--- Granger 因果检验 ---")
for cause, effect in [('waiting', 'eruptions'), ('eruptions', 'waiting')]:
    print(f"\n原假设: {cause} 不是 {effect} 的 Granger 原因")
    test_data = df[[effect, cause]].values
    try:
        gc_result = grangercausalitytests(test_data, maxlag=3, verbose=False)
        for lag in range(1, 4):
            f_stat = gc_result[lag][0]['ssr_ftest'][0]
            p_val = gc_result[lag][0]['ssr_ftest'][1]
            print(f"  滞后 {lag} 阶: F={f_stat:.3f}, p-value={p_val:.4f}")
    except Exception as e:
        print(f"  检验出错: {e}")

# =========================================================================
# 方向5：因果发现扩展（在原始 Granger 检验之后添加）
# =========================================================================
print("\n--- 方向5：因果发现扩展 (互信息延迟曲线、贝叶斯网络) ---")
# 互信息延迟曲线
max_lag = 10
mi_wait_to_eru = []
mi_eru_to_wait = []
for lag in range(1, max_lag+1):
    X_lag = df['waiting'].shift(lag).dropna().values.reshape(-1,1)
    y_lag = df['eruptions'].iloc[lag:].values
    mi = mutual_info_regression(X_lag, y_lag)[0]
    mi_wait_to_eru.append(mi)
    X_lag2 = df['eruptions'].shift(lag).dropna().values.reshape(-1,1)
    y_lag2 = df['waiting'].iloc[lag:].values
    mi2 = mutual_info_regression(X_lag2, y_lag2)[0]
    mi_eru_to_wait.append(mi2)

plt.figure(figsize=(8,5))
plt.plot(range(1, max_lag+1), mi_wait_to_eru, 'ro-', label='waiting → eruptions')
plt.plot(range(1, max_lag+1), mi_eru_to_wait, 'bs-', label='eruptions → waiting')
plt.xlabel('滞后')
plt.ylabel('互信息')
plt.title('互信息延迟曲线 (非线性因果指示)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'causal_mi_lag.png'), dpi=150)
plt.close()
print("已保存: causal_mi_lag.png")

# 贝叶斯网络结构学习 (如果 pgmpy 可用)
if PGMPY_AVAILABLE:
    print("\n尝试贝叶斯网络结构学习...")
    df_disc = df.copy()
    df_disc['eruptions_cat'] = pd.cut(df_disc['eruptions'], bins=3, labels=['short', 'medium', 'long'])
    df_disc['waiting_cat'] = pd.cut(df_disc['waiting'], bins=3, labels=['short', 'medium', 'long'])
    data_disc = df_disc[['eruptions_cat', 'waiting_cat']].dropna()
    try:
        hc = HillClimbSearch(data_disc)
        best_model = hc.estimate(scoring_method=BicScore(data_disc))
        print("学习到的有向边:", best_model.edges())
        from pgmpy.plotting import NetworkPlot
        plot = NetworkPlot(best_model)
        plot.plot()
        plt.savefig(os.path.join(output_dir, 'bayesian_network.png'), dpi=150)
        plt.close()
        print("已保存: bayesian_network.png")
    except Exception as e:
        print(f"贝叶斯网络学习失败: {e}")
else:
    print("pgmpy 未安装，跳过贝叶斯网络学习")

# 继续原始模型信息准则和残差诊断
print("\n--- 模型信息准则 (AIC/BIC) ---")
X_ols = sm.add_constant(df['waiting'])
model_ols = sm.OLS(df['eruptions'], X_ols).fit()
print(f"线性回归: AIC={model_ols.aic:.2f}, BIC={model_ols.bic:.2f}")
df['waiting_sq'] = df['waiting'] ** 2
X_quad = sm.add_constant(df[['waiting', 'waiting_sq']])
model_quad = sm.OLS(df['eruptions'], X_quad).fit()
print(f"二次回归: AIC={model_quad.aic:.2f}, BIC={model_quad.bic:.2f}")

print("\n--- 残差诊断 (全局线性模型) ---")
residuals_ols = model_ols.resid
dw_stat = durbin_watson(residuals_ols)
print(f"Durbin-Watson: {dw_stat:.4f}")
lb_result = acorr_ljungbox(residuals_ols, lags=[5, 10, 15], return_df=True)
print("\nLjung-Box 残差自相关检验:")
print(lb_result.round(6))
arch_result = het_arch(residuals_ols, nlags=5)
print(f"\nARCH-LM 检验 (滞后5阶): LM={arch_result[0]:.4f}, p-value={arch_result[1]:.4f}")

# 残差 ACF 图（单图）
fig, ax = plt.subplots(figsize=(12, 5))
resid_acf, resid_conf = acf(residuals_ols, nlags=20, alpha=0.05, fft=True)
lags = np.arange(len(resid_acf))
ax.bar(lags, resid_acf, color='steelblue', alpha=0.8)
ax.fill_between(lags, resid_conf[:, 0], resid_conf[:, 1], color='red', alpha=0.2, label='95% 置信区间')
ax.axhline(y=0, color='black', linewidth=0.5)
ax.set_xlabel('滞后')
ax.set_ylabel('自相关系数')
ax.set_title('模型残差 ACF')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'residual_acf.png'), dpi=150)
plt.close()

# =========================================================================
# 方向10：可解释性分析（放在模型诊断之后、动态预报之前）
# =========================================================================
print("\n" + "=" * 70)
print("方向10：可解释性分析 (Lasso 全量特征重要性、SHAP、HMM符号化转移矩阵)")
print("=" * 70)

# 构造与滚动预测相同的特征集（但使用全量数据，无信息泄露，仅用于解释）
df_lag_temp = df.copy()
df_lag_temp['eruptions_next'] = df_lag_temp['eruptions'].shift(-1)
df_lag_temp = df_lag_temp.dropna().reset_index(drop=True)
df_lag_temp['waiting_sq'] = df_lag_temp['waiting'] ** 2
df_lag_temp['eruptions_sq'] = df_lag_temp['eruptions'] ** 2
df_lag_temp['waiting_x_eruptions'] = df_lag_temp['waiting'] * df_lag_temp['eruptions']
df_lag_temp['waiting_diff'] = df_lag_temp['waiting'].diff().fillna(0)
df_lag_temp['eruptions_diff'] = df_lag_temp['eruptions'].diff().fillna(0)
for w in [3, 5]:
    df_lag_temp[f'waiting_roll_mean_{w}'] = df_lag_temp['waiting'].rolling(w, min_periods=1).mean()
    df_lag_temp[f'eruptions_roll_mean_{w}'] = df_lag_temp['eruptions'].rolling(w, min_periods=1).mean()
    df_lag_temp[f'waiting_roll_std_{w}'] = df_lag_temp['waiting'].rolling(w, min_periods=1).std().fillna(0)

feat_full = ['waiting', 'eruptions', 'waiting_sq', 'eruptions_sq', 'waiting_x_eruptions',
             'waiting_diff', 'eruptions_diff', 'waiting_roll_mean_3', 'eruptions_roll_mean_3',
             'waiting_roll_std_3', 'waiting_roll_mean_5', 'eruptions_roll_mean_5']
X_lasso_full = df_lag_temp[feat_full].values
y_lasso_full = df_lag_temp['eruptions_next'].values

scaler_lasso = StandardScaler()
X_lasso_scaled = scaler_lasso.fit_transform(X_lasso_full)
lasso_full = Lasso(alpha=0.01, random_state=SEED, max_iter=5000)
lasso_full.fit(X_lasso_scaled, y_lasso_full)

coef_abs = np.abs(lasso_full.coef_)
importance = pd.DataFrame({'feature': feat_full, 'coef_abs': coef_abs}).sort_values('coef_abs', ascending=False)
print("\nLasso 全量特征重要性 (绝对值系数):")
print(importance.to_string(index=False))

plt.figure(figsize=(12,6))
plt.barh(importance['feature'], importance['coef_abs'], color='steelblue')
plt.xlabel('系数绝对值')
plt.title('Lasso 特征重要性 (全量数据，预测下次喷发时长)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'lasso_feature_importance_full.png'), dpi=150)
plt.close()
print("已保存: lasso_feature_importance_full.png")

# SHAP 分析
if SHAP_AVAILABLE:
    print("\n计算 SHAP 值 (使用前100个样本，可能需要几秒钟)...")
    try:
        explainer = shap.Explainer(lasso_full, X_lasso_scaled, feature_names=feat_full)
        shap_values = explainer(X_lasso_scaled[:100])
        shap.summary_plot(shap_values, X_lasso_scaled[:100], feature_names=feat_full, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_summary.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("已保存: shap_summary.png")
    except Exception as e:
        print(f"SHAP 计算失败: {e}")
else:
    print("shap 未安装，跳过 SHAP 分析")

# HMM 转移矩阵符号化解释 (如果可用)
if HMM_AVAILABLE and 'hmm_global' in locals():
    transmat = hmm_global.transmat_
    means = hmm_global.means_[:, 0]
    order = np.argsort(means)
    # 使用之前定义的状态名
    state_names_ordered = [state_names[i] for i in order]
    transmat_ordered = transmat[order][:, order]
    plt.figure(figsize=(8,6))
    sns.heatmap(transmat_ordered, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=state_names_ordered, yticklabels=state_names_ordered)
    plt.title('HMM 状态转移概率 (按喷发时长排序)')
    plt.xlabel('下一状态')
    plt.ylabel('当前状态')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hmm_transmat_symbolic.png'), dpi=150)
    plt.close()
    print("已保存: hmm_transmat_symbolic.png")

# =============================================================================
# 11. 动态预报模型（滚动一步向前预测，支持多状态无泄露）
# =============================================================================
print("\n" + "=" * 70)
print("动态预报模型（滚动一步向前预测，在线状态推断）")
print("=" * 70)

# 构造滞后数据
df_lag = df.copy()
df_lag['eruptions_next'] = df_lag['eruptions'].shift(-1)
df_lag = df_lag.dropna().reset_index(drop=True)

INIT_TRAIN = 180
VAL_END = 221
n = len(df_lag)
print(f"嵌套滚动窗口: 初始训练={INIT_TRAIN}, 验证集={VAL_END - INIT_TRAIN}, 最终测试={n - VAL_END}")

# 构造特征（不依赖任何未来信息）
df_lag['waiting_sq'] = df_lag['waiting'] ** 2
df_lag['eruptions_sq'] = df_lag['eruptions'] ** 2
df_lag['waiting_x_eruptions'] = df_lag['waiting'] * df_lag['eruptions']
df_lag['waiting_diff'] = df_lag['waiting'].diff().fillna(0)
df_lag['eruptions_diff'] = df_lag['eruptions'].diff().fillna(0)
for w in [3, 5]:
    df_lag[f'waiting_roll_mean_{w}'] = df_lag['waiting'].rolling(w, min_periods=1).mean()
    df_lag[f'eruptions_roll_mean_{w}'] = df_lag['eruptions'].rolling(w, min_periods=1).mean()
    df_lag[f'waiting_roll_std_{w}'] = df_lag['waiting'].rolling(w, min_periods=1).std().fillna(0)

feat_base = ['waiting', 'eruptions']
# feat_full 已定义，但这里重新从 df_lag 取列
feat_full_list = ['waiting', 'eruptions', 'waiting_sq', 'eruptions_sq', 'waiting_x_eruptions',
                  'waiting_diff', 'eruptions_diff', 'waiting_roll_mean_3', 'eruptions_roll_mean_3',
                  'waiting_roll_std_3', 'waiting_roll_mean_5', 'eruptions_roll_mean_5']
X_waiting = df_lag[['waiting']].values
X_base = df_lag[feat_base].values
X_full = df_lag[feat_full_list].values
y = df_lag['eruptions_next'].values

# 验证集滚动预测（同时在线推断状态）
print("\n--- 验证集滚动预测（在线状态推断）---")
preds_lag_val = []
preds_multi_val = []
preds_lasso_val = []
preds_regime_val = []
states_val = []

for i in range(INIT_TRAIN, VAL_END):
    # 1. 全局滞后回归
    model = LinearRegression().fit(X_waiting[:i], y[:i])
    preds_lag_val.append(model.predict(X_waiting[i:i+1])[0])

    # 2. 复合特征回归
    model = LinearRegression().fit(X_base[:i], y[:i])
    preds_multi_val.append(model.predict(X_base[i:i+1])[0])

    # 3. Lasso (滚动标准化)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_full[:i])
    X_te_scaled = scaler.transform(X_full[i:i+1])
    model = Lasso(alpha=0.01, random_state=SEED, max_iter=5000)
    model.fit(X_tr_scaled, y[:i])
    preds_lasso_val.append(model.predict(X_te_scaled)[0])

    # 4. 分状态回归：在线推断当前时刻的隐状态（使用历史数据重新拟合HMM）
    if HMM_AVAILABLE:
        hist_obs = df_lag[['eruptions', 'waiting']].values[:i+1]
        if i+1 >= best_n_hmm * 2:
            try:
                hmm_local = GaussianHMM(n_components=best_n_hmm, covariance_type='full',
                                        random_state=SEED, n_iter=50)
                hmm_local.fit(hist_obs)
                current_state = hmm_local.predict(hist_obs)[-1]
            except:
                current_state = 0
        else:
            current_state = 0
        states_val.append(current_state)
        hist_states = hmm_local.predict(hist_obs[:-1])
        mask = (hist_states == current_state)
        if mask.sum() >= 5:
            X_tr_regime = X_base[:i][mask]
            y_tr_regime = y[:i][mask]
            model_regime = LinearRegression().fit(X_tr_regime, y_tr_regime)
        else:
            model_regime = LinearRegression().fit(X_base[:i], y[:i])
        preds_regime_val.append(model_regime.predict(X_base[i:i+1])[0])
    else:
        model_regime = LinearRegression().fit(X_base[:i], y[:i])
        preds_regime_val.append(model_regime.predict(X_base[i:i+1])[0])

actuals_val = y[INIT_TRAIN:VAL_END]

# 在验证集上寻找最优集成权重（Lasso + 分状态回归）
best_rmse_val = float('inf')
best_w = None
for w1 in np.arange(0.1, 0.9, 0.05):
    w2 = 1 - w1
    preds_w = [w1 * a + w2 * b for a, b in zip(preds_lasso_val, preds_regime_val)]
    rmse_w = np.sqrt(mean_squared_error(actuals_val, preds_w))
    if rmse_w < best_rmse_val:
        best_rmse_val = rmse_w
        best_w = (w1, w2)

print(f"验证集最优权重: Lasso={best_w[0]:.2f}, Regime={best_w[1]:.2f}, 验证RMSE={best_rmse_val:.4f}")

# 最终测试集滚动预测（使用固定权重）
print("\n--- 最终测试集滚动预测 ---")
preds_lag_test = []
preds_multi_test = []
preds_lasso_test = []
preds_regime_test = []
states_test = []

for i in range(VAL_END, n):
    model = LinearRegression().fit(X_waiting[:i], y[:i])
    preds_lag_test.append(model.predict(X_waiting[i:i+1])[0])

    model = LinearRegression().fit(X_base[:i], y[:i])
    preds_multi_test.append(model.predict(X_base[i:i+1])[0])

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_full[:i])
    X_te_scaled = scaler.transform(X_full[i:i+1])
    model = Lasso(alpha=0.01, random_state=SEED, max_iter=5000)
    model.fit(X_tr_scaled, y[:i])
    preds_lasso_test.append(model.predict(X_te_scaled)[0])

    if HMM_AVAILABLE:
        hist_obs = df_lag[['eruptions', 'waiting']].values[:i+1]
        if i+1 >= best_n_hmm * 2:
            try:
                hmm_local = GaussianHMM(n_components=best_n_hmm, covariance_type='full',
                                        random_state=SEED, n_iter=50)
                hmm_local.fit(hist_obs)
                current_state = hmm_local.predict(hist_obs)[-1]
            except:
                current_state = 0
        else:
            current_state = 0
        states_test.append(current_state)
        hist_states = hmm_local.predict(hist_obs[:-1])
        mask = (hist_states == current_state)
        if mask.sum() >= 5:
            X_tr_regime = X_base[:i][mask]
            y_tr_regime = y[:i][mask]
            model_regime = LinearRegression().fit(X_tr_regime, y_tr_regime)
        else:
            model_regime = LinearRegression().fit(X_base[:i], y[:i])
        preds_regime_test.append(model_regime.predict(X_base[i:i+1])[0])
    else:
        model_regime = LinearRegression().fit(X_base[:i], y[:i])
        preds_regime_test.append(model_regime.predict(X_base[i:i+1])[0])

actuals_test = y[VAL_END:]

rmse_lag = np.sqrt(mean_squared_error(actuals_test, preds_lag_test))
rmse_multi = np.sqrt(mean_squared_error(actuals_test, preds_multi_test))
rmse_lasso = np.sqrt(mean_squared_error(actuals_test, preds_lasso_test))
rmse_regime = np.sqrt(mean_squared_error(actuals_test, preds_regime_test))

preds_ensemble = [best_w[0] * a + best_w[1] * b for a, b in zip(preds_lasso_test, preds_regime_test)]
rmse_ensemble = np.sqrt(mean_squared_error(actuals_test, preds_ensemble))

# 最优集成残差诊断
ensemble_residuals = actuals_test - np.array(preds_ensemble)
print("\n--- 最优集成模型残差诊断 ---")
print(f"Durbin-Watson: {durbin_watson(ensemble_residuals):.4f}")
lb_ens = acorr_ljungbox(ensemble_residuals, lags=[5], return_df=True)
print(f"Ljung-Box (lag 5): {lb_ens['lb_stat'].iloc[0]:.4f}, p={lb_ens['lb_pvalue'].iloc[0]:.4f}")
arch_ens = het_arch(ensemble_residuals, nlags=5)
print(f"ARCH-LM (lag 5): LM={arch_ens[0]:.4f}, p={arch_ens[1]:.4f}")

# 性能汇总
print("\n" + "=" * 65)
print("动态预报模型性能汇总（RMSE）")
print("=" * 65)
print(f"{'模型':<35} {'RMSE':>8}")
print("-" * 65)
print(f"{'全局滞后回归 (仅 waiting)':<35} {rmse_lag:>8.4f}")
print(f"{'复合特征回归 (waiting+eruptions)':<35} {rmse_multi:>8.4f}")
print(f"{'全局 Lasso (full features)':<35} {rmse_lasso:>8.4f}")
print(f"{'分状态线性回归 (在线HMM)':<35} {rmse_regime:>8.4f}")
print(f"{'★ 最优集成 (Lasso + 分状态)':<35} {rmse_ensemble:>8.4f} w={best_w[0]:.2f}/{best_w[1]:.2f}")
print("=" * 65)

# 最终可视化（图13）
t_vals = np.arange(VAL_END, n)
fig, axes = plt.subplots(2, 1, figsize=(14, 10))
ax = axes[0]
ax.plot(t_vals, actuals_test, 'b-', lw=2, alpha=0.8, label='实际下次喷发时长')
ax.plot(t_vals, preds_lag_test, 'gray', linestyle='--', alpha=0.5, label=f'全局滞后 (RMSE={rmse_lag:.4f})')
ax.plot(t_vals, preds_multi_test, 'orange', linestyle='-.', alpha=0.5, label=f'复合特征 (RMSE={rmse_multi:.4f})')
ax.plot(t_vals, preds_regime_test, 'g--', lw=1.5, alpha=0.7, label=f'分状态 (RMSE={rmse_regime:.4f})')
ax.plot(t_vals, preds_lasso_test, 'r-', lw=1.5, alpha=0.7, label=f'Lasso (RMSE={rmse_lasso:.4f})')
ax.plot(t_vals, preds_ensemble, 'm-', lw=2.5, alpha=0.9, label=f'★ 集成 (RMSE={rmse_ensemble:.4f})')
ax.set_xlabel('观测序号 (t → t+1)')
ax.set_ylabel('喷发时长 (分钟)')
ax.set_title('动态预报模型对比（最终测试集，无信息泄露）')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

ax = axes[1]
errors = [actuals_test - np.array(preds_lag_test),
          actuals_test - np.array(preds_multi_test),
          actuals_test - np.array(preds_regime_test),
          actuals_test - np.array(preds_lasso_test),
          actuals_test - np.array(preds_ensemble)]
colors = ['gray', 'orange', 'green', 'red', 'purple']
labels = ['全局滞后', '复合特征', '分状态', 'Lasso', '集成']
for err, col, lab in zip(errors, colors, labels):
    ax.hist(err, bins=12, alpha=0.4, color=col, density=True, label=f'{lab} (σ={err.std():.3f})')
ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
ax.set_xlabel('预测误差 (实际 - 预测)')
ax.set_ylabel('密度')
ax.set_title('预测误差分布对比')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'final_comparison.png'), dpi=150)
plt.close()

print("\n分析完成。所有图表已保存至:", output_dir)