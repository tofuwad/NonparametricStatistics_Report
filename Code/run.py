# -*- coding: utf-8 -*-
"""
老忠实泉 (Old Faithful) 非参数分析优化版
- 融合 R 版本统计推断 (秩检验、游程检验、KDE/ECDF)
- 保留 Python 滚动预测框架 (LOESS, GP, GAM, 集成)
- 新增 Bootstrap 置信区间与模型诊断
- 模块化设计，输出结构化报告
- 【视觉增强】所有图表样式优化，更清晰美观
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import gaussian_kde, spearmanr, mannwhitneyu
from scipy.interpolate import interp1d
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.model_selection import KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.sandbox.stats.runs import runstest_1samp

# 可选库
GAM_AVAILABLE = False
try:
    from pygam import LinearGAM, s
    GAM_AVAILABLE = True
except ImportError:
    print("[提示] pygam 未安装，跳过 GAM 模型")

HMM_AVAILABLE = False
try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    print("[提示] hmmlearn 未安装，分状态回归将使用全局模型")

# ---------------------------- 全局设置（视觉优化）----------------------------
warnings.filterwarnings('ignore')
# 使用 seaborn 风格，并自定义字体和网格
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120                # 屏幕显示清晰
plt.rcParams['savefig.dpi'] = 300              # 保存高分辨率
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['lines.markersize'] = 6

SEED = 42
np.random.seed(SEED)

OUTPUT_DIR = "Output_Optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("老忠实泉非参数分析优化版 (统计推断 + 滚动预测 + 置信区间)")
print("=" * 70)

# ========================== 数据加载 ==========================
df = pd.read_csv('../Data/faithful.csv')   # 假设数据位于 Data/ 下
# 若没有 Data 目录，可尝试从 statsmodels 或直接加载内置数据集
# 这里假定文件存在，若需自动获取可取消注释：
# import statsmodels.api as sm
# df = sm.datasets.get_rdataset('faithful').data
print(f"\n样本量: {len(df)}")
print("描述性统计:\n", df.describe().round(3))

# ========================== 模块 1: 单变量 KDE & ECDF ==========================
def module1_kde_ecdf(df, out_dir):
    """绘制核密度估计和经验累积分布，突出双峰特征"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = ['#1f77b4', '#d62728']   # 蓝、红
    for idx, col in enumerate(['eruptions', 'waiting']):
        ax_kde = axes[0, idx]
        sns.kdeplot(data=df, x=col, fill=True, bw_method='scott', ax=ax_kde,
                    color=colors[idx], alpha=0.7, linewidth=2.5)
        ax_kde.set_title(f'{col} 核密度估计 (KDE)', fontsize=14, fontweight='bold')
        ax_kde.grid(True, linestyle='--', alpha=0.6)

        ax_ecdf = axes[1, idx]
        sns.ecdfplot(data=df, x=col, ax=ax_ecdf, color=colors[idx],
                     linewidth=3, alpha=0.8)
        ax_ecdf.set_title(f'{col} 经验累积分布 (ECDF)', fontsize=14, fontweight='bold')
        ax_ecdf.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '01_kde_ecdf.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  [模块1] KDE/ECDF 图表已保存")

# ========================== 模块 2: 二维 KDE ==========================
def module2_2dkde(df, out_dir):
    """二维核密度估计显示双簇结构"""
    fig, ax = plt.subplots(figsize=(9, 7))
    # 增加等高线层次，使用更鲜艳的颜色
    sns.kdeplot(data=df, x='waiting', y='eruptions', fill=True, cmap='viridis',
                thresh=0.05, ax=ax, alpha=0.8, levels=15)
    ax.scatter(df['waiting'], df['eruptions'], alpha=0.25, s=15, color='white', edgecolor='k', linewidth=0.3)
    ax.set_title('二维 KDE 密度图（双簇特征）', fontsize=15, fontweight='bold')
    ax.set_xlabel('等待时间 (分钟)', fontsize=13)
    ax.set_ylabel('喷发时长 (分钟)', fontsize=13)
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '02_2d_kde.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  [模块2] 二维 KDE 图表已保存")

# ========================== 模块 3: 非参数统计检验 ==========================
def module3_statistical_tests(df):
    """执行 Spearman 相关、Wilcoxon 秩和、手动游程检验"""
    print("\n--- 模块 3: 非参数统计推断 ---")
    # Spearman
    rho, p_spearman = spearmanr(df['waiting'], df['eruptions'])
    print(f"  [Spearman] 相关系数 = {rho:.4f}, p-value = {p_spearman:.2e}")
    print("  结论: 存在极强单调正相关（不依赖正态假设）")

    # Wilcoxon
    short = df[df['waiting'] < 70]['eruptions']
    long  = df[df['waiting'] >= 70]['eruptions']
    u_stat, p_wilcox = mannwhitneyu(short, long, alternative='two-sided')
    print(f"  [Wilcoxon] 短等待 vs 长等待喷发时长差异 p-value = {p_wilcox:.2e}")
    print("  结论: 两组中位数存在极其显著差异")

    # ---- 手动游程检验 ----
    def runs_test_manual(x):
        median_val = np.median(x)
        binary = (x > median_val).astype(int)
        n = len(binary)
        n1 = np.sum(binary)
        n0 = n - n1
        runs = 1
        for i in range(1, n):
            if binary[i] != binary[i-1]:
                runs += 1
        mean_runs = 1 + (2 * n0 * n1) / n
        var_runs = (2 * n0 * n1 * (2 * n0 * n1 - n)) / (n**2 * (n - 1))
        if var_runs <= 0:
            return np.nan, 1.0
        z = (runs - mean_runs) / np.sqrt(var_runs)
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        return z, p

    z_runs, p_runs = runs_test_manual(df['eruptions'].values)
    print(f"  [Runs test] 统计量 = {z_runs:.4f}, p-value = {p_runs:.4f}")
    if p_runs < 0.05:
        print("  结论: 序列存在显著非随机性（自相关/聚类）")
    else:
        print("  结论: 未拒绝随机性假设")

    return {'rho': rho, 'p_spearman': p_spearman, 'p_wilcox': p_wilcox, 'p_runs': p_runs}

# ========================== 模块 4: 基础 EDA (Q-Q, ACF) ==========================
def module4_eda_plots(df, out_dir):
    """绘制 Q-Q 图和自相关图"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, col, title in zip(axes, ['eruptions', 'waiting'], ['喷发时长', '等待时间']):
        stats.probplot(df[col], dist="norm", plot=ax)
        ax.get_lines()[0].set_marker('o')
        ax.get_lines()[0].set_markersize(5)
        ax.get_lines()[0].set_alpha(0.7)
        ax.get_lines()[1].set_color('red')
        ax.get_lines()[1].set_linewidth(2.5)
        ax.set_title(f'Q-Q 图: {title}', fontsize=14, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xlabel('理论分位数', fontsize=12)
        ax.set_ylabel('样本分位数', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '03_qqplot.png'), dpi=300, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    maxlags = 20
    for ax, col, title in zip(axes, ['eruptions', 'waiting'], ['喷发时长 ACF', '等待时间 ACF']):
        acf_vals, conf_int = acf(df[col].values, nlags=maxlags, alpha=0.05, fft=True)
        lags = np.arange(len(acf_vals))
        ax.bar(lags, acf_vals, color='#2ca02c', alpha=0.7, edgecolor='k', linewidth=0.5)
        ax.fill_between(lags, conf_int[:, 0], conf_int[:, 1], color='#d62728', alpha=0.25, label='95% CI')
        ax.axhline(y=0, color='black', lw=1)
        ax.set_xlabel('滞后', fontsize=12)
        ax.set_ylabel('自相关系数', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', frameon=True)
        ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '04_acf.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  [模块4] Q-Q/ACF 图表已保存")

# ========================== 模块 5: 聚类分析 (KMeans + GMM) ==========================
def module5_clustering(df, out_dir):
    print("\n--- 模块 5: 聚类分析 ---")
    # KMeans 最优 k
    k_range = range(2, 11)
    sil_scores, inertias = [], []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = kmeans.fit_predict(df[['eruptions', 'waiting']])
        inertias.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(df[['eruptions', 'waiting']], labels))
    optimal_k = k_range[np.argmax(sil_scores)]
    print(f"  KMeans 最优 k = {optimal_k} (轮廓系数 = {max(sil_scores):.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].plot(k_range, inertias, 'bo-', linewidth=2.5, markersize=8)
    axes[0].axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, label=f'最优 k={optimal_k}')
    axes[0].set_xlabel('聚类数 k', fontsize=12)
    axes[0].set_ylabel('簇内离差平方和', fontsize=12)
    axes[0].set_title('肘部图', fontsize=14, fontweight='bold')
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    axes[1].plot(k_range, sil_scores, 'go-', linewidth=2.5, markersize=8)
    axes[1].axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, label=f'最优 k={optimal_k}')
    axes[1].set_xlabel('聚类数 k', fontsize=12)
    axes[1].set_ylabel('平均轮廓系数', fontsize=12)
    axes[1].set_title('轮廓系数法', fontsize=14, fontweight='bold')
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '05_kmeans_selection.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 最终 KMeans 聚类图
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=SEED, n_init=10)
    df['cluster'] = kmeans_final.fit_predict(df[['eruptions', 'waiting']])
    centers = kmeans_final.cluster_centers_
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    palette = sns.color_palette("tab10", optimal_k)  # 使用更鲜明的调色板
    for i, cid in enumerate(sorted(df['cluster'].unique())):
        cdata = df[df['cluster'] == cid]
        axes[0].scatter(cdata['waiting'], cdata['eruptions'], c=[palette[i]],
                        label=f'簇 {cid+1} (n={len(cdata)})', alpha=0.75, s=80, edgecolors='k', linewidth=0.5)
    axes[0].scatter(centers[:, 1], centers[:, 0], c='black', marker='X', s=250, label='中心')
    axes[0].set_xlabel('等待时间 (分钟)', fontsize=13)
    axes[0].set_ylabel('喷发时长 (分钟)', fontsize=13)
    axes[0].set_title(f'K-Means 聚类 (k={optimal_k})', fontsize=15, fontweight='bold')
    axes[0].legend(loc='best', frameon=True)
    axes[0].grid(True, linestyle=':', alpha=0.6)

    for i, cid in enumerate(sorted(df['cluster'].unique())):
        cdata = df[df['cluster'] == cid]
        axes[1].hist(cdata['waiting'], bins=20, alpha=0.5, color=palette[i], density=True,
                     label=f'簇 {cid+1}: μ={cdata["waiting"].mean():.1f}', edgecolor='k', linewidth=0.5)
    axes[1].set_xlabel('等待时间 (分钟)', fontsize=13)
    axes[1].set_ylabel('密度', fontsize=13)
    axes[1].set_title('各簇等待时间分布', fontsize=15, fontweight='bold')
    axes[1].legend(loc='best', frameon=True)
    axes[1].grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '06_clustering_result.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # GMM BIC
    n_comp_range = range(1, 7)
    bics_gmm = []
    for n in n_comp_range:
        gmm = GaussianMixture(n_components=n, random_state=SEED, covariance_type='full')
        gmm.fit(df[['eruptions', 'waiting']])
        bics_gmm.append(gmm.bic(df[['eruptions', 'waiting']]))
    best_n_gmm = n_comp_range[np.argmin(bics_gmm)]
    print(f"  GMM 最优分量数 = {best_n_gmm} (BIC = {min(bics_gmm):.2f})")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(n_comp_range, bics_gmm, 'ro-', linewidth=2.5, markersize=8)
    ax.axvline(x=best_n_gmm, color='blue', linestyle='--', linewidth=2, label=f'最优={best_n_gmm}')
    ax.set_xlabel('分量数', fontsize=12)
    ax.set_ylabel('BIC', fontsize=12)
    ax.set_title('GMM 模型选择', fontsize=14, fontweight='bold')
    ax.legend(frameon=True)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '07_gmm_bic.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # HMM (固定状态=2)
    BEST_N_HMM = 2
    print(f"  HMM 固定状态数 = {BEST_N_HMM}")
    if HMM_AVAILABLE:
        X_hmm = df[['eruptions', 'waiting']].values
        hmm_demo = GaussianHMM(n_components=BEST_N_HMM, covariance_type='full',
                               random_state=SEED, n_iter=200, init_params='kmeans')
        hmm_demo.fit(X_hmm)
        states_demo = hmm_demo.predict(X_hmm)
        df['hmm_state'] = states_demo
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.fill_between(df.index, 0, states_demo, alpha=0.7, step='mid', color='steelblue', edgecolor='k')
        ax.set_ylim(-0.1, BEST_N_HMM - 0.9)
        ax.set_yticks(range(BEST_N_HMM))
        ax.set_yticklabels(['状态1', '状态2'])
        ax.set_title('HMM 状态序列 (状态数=2)', fontsize=14, fontweight='bold')
        ax.set_xlabel('观测序号', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, '08_hmm_states_fixed.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("  [提示] hmmlearn 未安装，跳过 HMM 状态图")
    print("  [模块5] 聚类分析完成")

def module6_rolling_forecast(df, out_dir):
    print("\n--- 模块 6: 滚动预测 (一步 ahead) 与置信区间 ---")
    # 构造滞后特征
    df_lag = df.copy()
    df_lag['eruptions_next'] = df_lag['eruptions'].shift(-1)
    df_lag = df_lag.dropna().reset_index(drop=True)
    X_waiting = df_lag[['waiting']].values
    y = df_lag['eruptions_next'].values
    n = len(df_lag)
    INIT_TRAIN = 180
    print(f"  初始训练: {INIT_TRAIN}, 测试集: {n - INIT_TRAIN}")

    # 选择 LOESS frac (CV)
    def select_loess_frac_fine(X, y, frac_candidates, n_splits=5):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        best_frac = 0.4
        best_score = np.inf
        for frac in frac_candidates:
            scores = []
            for train_idx, val_idx in kf.split(X):
                x_tr, y_tr = X[train_idx], y[train_idx]
                x_val, y_val = X[val_idx], y[val_idx]
                res = lowess(y_tr, x_tr, frac=frac, return_sorted=True)
                interp = interp1d(res[:, 0], res[:, 1], bounds_error=False, fill_value="extrapolate")
                pred = interp(x_val)
                pred = np.nan_to_num(pred, nan=np.mean(y_tr))
                scores.append(np.sqrt(mean_squared_error(y_val, pred)))
            avg_rmse = np.mean(scores)
            if avg_rmse < best_score:
                best_score = avg_rmse
                best_frac = frac
        return best_frac, best_score

    frac_candidates = np.arange(0.20, 0.81, 0.02)
    best_frac, best_cv_rmse = select_loess_frac_fine(X_waiting[:INIT_TRAIN].flatten(),
                                                     y[:INIT_TRAIN],
                                                     frac_candidates)
    print(f"  LOESS 精细搜索: 最优 frac = {best_frac:.2f} (CV RMSE={best_cv_rmse:.4f})")

    # 高斯过程核
    kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(0.1, (0.01, 1.0))

    # 存储预测
    preds_regime, preds_loess, preds_gp = [], [], []
    preds_loess_lower, preds_loess_upper = [], []
    preds_gp_std = []
    preds_gam = [] if GAM_AVAILABLE else None

    # 滚动循环
    for i in range(INIT_TRAIN, n):
        X_tr_wait = X_waiting[:i]
        y_tr = y[:i]
        x_te = X_waiting[i:i+1].flatten()[0]

        # ---- 1. 分状态回归 (HMM) ----
        if HMM_AVAILABLE:
            hist_obs = df_lag[['eruptions', 'waiting']].values[:i+1]
            try:
                hmm_local = GaussianHMM(n_components=2, covariance_type='full',
                                        random_state=SEED, n_iter=100000, tol=1e-2,
                                        init_params='kmeans')
                hmm_local.fit(hist_obs)
                current_state = hmm_local.predict(hist_obs)[-1]
                hist_states = hmm_local.predict(hist_obs[:-1])
                mask = (hist_states == current_state)
                if mask.sum() >= 5:
                    model_regime = LinearRegression().fit(X_tr_wait[mask], y_tr[mask])
                else:
                    model_regime = LinearRegression().fit(X_tr_wait, y_tr)
            except:
                model_regime = LinearRegression().fit(X_tr_wait, y_tr)
        else:
            model_regime = LinearRegression().fit(X_tr_wait, y_tr)
        pred_regime = model_regime.predict(np.array([[x_te]]))[0]
        preds_regime.append(pred_regime)

        # ---- 2. LOESS (点预测) ----
        res = lowess(y_tr, X_tr_wait.flatten(), frac=best_frac, return_sorted=True)
        interp = interp1d(res[:, 0], res[:, 1], bounds_error=False, fill_value="extrapolate")
        pred_loess = interp([x_te])[0]
        if np.isnan(pred_loess):
            pred_loess = np.mean(y_tr)
        preds_loess.append(pred_loess)

        # ---- 3. LOESS Bootstrap 置信区间 ----
        if i % 10 == 0 or i == INIT_TRAIN:
            n_boot = 100
            boot_preds = []
            x_tr_flat = X_tr_wait.flatten()
            for _ in range(n_boot):
                idx = np.random.choice(len(x_tr_flat), size=len(x_tr_flat), replace=True)
                res_boot = lowess(y_tr[idx], x_tr_flat[idx], frac=best_frac, return_sorted=True)
                interp_boot = interp1d(res_boot[:, 0], res_boot[:, 1], bounds_error=False, fill_value="extrapolate")
                boot_preds.append(interp_boot([x_te])[0])
            boot_preds = np.array(boot_preds)
            boot_preds = boot_preds[~np.isnan(boot_preds)]
            if len(boot_preds) > 0:
                lower, upper = np.percentile(boot_preds, [2.5, 97.5])
            else:
                lower, upper = pred_loess, pred_loess
        preds_loess_lower.append(lower)
        preds_loess_upper.append(upper)

        # ---- 4. 高斯过程 ----
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=SEED)
        gp.fit(X_tr_wait, y_tr)
        pred_gp, std_gp = gp.predict(np.array([[x_te]]), return_std=True)
        preds_gp.append(pred_gp[0])
        preds_gp_std.append(std_gp[0])

        # ---- 5. GAM (可选) ----
        if GAM_AVAILABLE:
            try:
                gam = LinearGAM(s(0))
                gam.fit(X_tr_wait, y_tr)
                pred_gam = gam.predict(np.array([[x_te]]))[0]
            except:
                pred_gam = np.mean(y_tr)
            preds_gam.append(pred_gam)

    actuals = y[INIT_TRAIN:]

    # 计算 RMSE
    rmse_regime = np.sqrt(mean_squared_error(actuals, preds_regime))
    rmse_loess = np.sqrt(mean_squared_error(actuals, preds_loess))
    rmse_gp = np.sqrt(mean_squared_error(actuals, preds_gp))
    if GAM_AVAILABLE:
        rmse_gam = np.sqrt(mean_squared_error(actuals, preds_gam))
        preds_ensemble = np.mean([preds_loess, preds_gam, preds_gp], axis=0)
    else:
        preds_ensemble = np.mean([preds_loess, preds_gp], axis=0)
    rmse_ensemble = np.sqrt(mean_squared_error(actuals, preds_ensemble))

    print("\n  模型性能汇总 (RMSE, 分钟):")
    print("-" * 50)
    print(f"{'模型':<30} {'RMSE':>10}")
    print("-" * 50)
    print(f"{'分状态回归 (HMM=2)':<30} {rmse_regime:>10.4f}")
    print(f"{'LOESS (frac=' + f'{best_frac:.2f}' + ')':<30} {rmse_loess:>10.4f}")
    print(f"{'高斯过程 (Matern)':<30} {rmse_gp:>10.4f}")
    if GAM_AVAILABLE:
        print(f"{'广义加性模型 (GAM)':<30} {rmse_gam:>10.4f}")
    print(f"{'集成 (LOESS+GAM+GP)':<30} {rmse_ensemble:>10.4f}")
    print("-" * 50)

    residuals = actuals - np.array(preds_loess)
    dw = durbin_watson(residuals)
    lb = acorr_ljungbox(residuals, lags=[5, 10], return_df=True)
    shapiro_p = stats.shapiro(residuals).pvalue
    print("\n  LOESS 模型残差诊断:")
    print(f"    Durbin-Watson: {dw:.4f}")
    print(f"    Ljung-Box lag5: stat={lb['lb_stat'].iloc[0]:.4f}, p={lb['lb_pvalue'].iloc[0]:.4f}")
    print(f"    Ljung-Box lag10: stat={lb['lb_stat'].iloc[1]:.4f}, p={lb['lb_pvalue'].iloc[1]:.4f}")
    print(f"    Shapiro-Wilk 正态性 p-value: {shapiro_p:.4f}")

    # ---- 保存预测明细 ----
    summary_dict = {
        '实际值': actuals,
        '分状态预测': preds_regime,
        'LOESS预测': preds_loess,
        'LOESS_lower': preds_loess_lower,
        'LOESS_upper': preds_loess_upper,
        '高斯过程预测': preds_gp,
        'GP_std': preds_gp_std,
        '集成预测': preds_ensemble
    }
    if GAM_AVAILABLE:
        summary_dict['GAM预测'] = preds_gam
    pd.DataFrame(summary_dict).to_csv(os.path.join(out_dir, 'predictions_detail.csv'), index=False, encoding='utf-8-sig')

    # ---- 可视化 (横轴改为从 0 开始的测试集序号) ----
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    t_vals = np.arange(len(actuals))   # <--- 改动点：从 0 开始

    ax = axes[0]
    ax.plot(t_vals, actuals, 'b-', lw=3, alpha=0.85, label='实际值')
    ax.plot(t_vals, preds_regime, 'g--', lw=2, alpha=0.7, label=f'分状态 (RMSE={rmse_regime:.3f})')
    ax.plot(t_vals, preds_loess, 'c-', lw=2.5, alpha=0.8, label=f'LOESS (RMSE={rmse_loess:.3f})')
    ax.fill_between(t_vals, preds_loess_lower, preds_loess_upper, color='cyan', alpha=0.2, label='LOESS 95% CI')
    ax.plot(t_vals, preds_gp, 'purple', '-.', lw=2, alpha=0.7, label=f'GP (RMSE={rmse_gp:.3f})')
    if GAM_AVAILABLE:
        ax.plot(t_vals, preds_gam, 'brown', '-.', lw=2, alpha=0.7, label=f'GAM (RMSE={rmse_gam:.3f})')
    ax.plot(t_vals, preds_ensemble, 'k-', lw=3.5, alpha=0.9, label=f'集成 (RMSE={rmse_ensemble:.3f})')
    ax.set_xlabel('测试集序号 (预测步数)', fontsize=13)   # <--- 改动点：轴标签
    ax.set_ylabel('下次喷发时长 (分钟)', fontsize=13)
    ax.set_title('模型预测对比 (含 LOESS 置信区间)', fontsize=16, fontweight='bold')
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))          # 利用字典键唯一性去重
    ax.legend(unique.values(), unique.keys(), loc='upper right', frameon=True, fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)

    ax = axes[1]
    all_preds = [preds_regime, preds_loess, preds_gp, preds_ensemble]
    all_labels = ['分状态', 'LOESS', 'GP', '集成']
    colors = ['green', 'cyan', 'purple', 'black']
    if GAM_AVAILABLE:
        all_preds.insert(3, preds_gam)
        all_labels.insert(3, 'GAM')
        colors.insert(3, 'brown')
    for err, col, lab in zip([actuals - np.array(p) for p in all_preds], colors, all_labels):
        sns.histplot(err, bins=12, alpha=0.35, color=col, label=f'{lab} (σ={err.std():.3f})', kde=True, ax=ax)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel('预测误差 (实际 - 预测)', fontsize=13)
    ax.set_ylabel('密度', fontsize=13)
    ax.set_title('预测误差分布', fontsize=16, fontweight='bold')
    ax.legend(loc='best', frameon=True)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '09_forecast_with_ci.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  [模块6] 预测与置信区间图表已保存")
    return {'rmse': {'分状态': rmse_regime, 'LOESS': rmse_loess, 'GP': rmse_gp,
                     '集成': rmse_ensemble, **( {'GAM': rmse_gam} if GAM_AVAILABLE else {}) }}

# ========================== 主控函数 ==========================
def main():
    # 执行各模块
    module1_kde_ecdf(df, OUTPUT_DIR)
    module2_2dkde(df, OUTPUT_DIR)
    stat_results = module3_statistical_tests(df)
    module4_eda_plots(df, OUTPUT_DIR)
    module5_clustering(df, OUTPUT_DIR)
    forecast_results = module6_rolling_forecast(df, OUTPUT_DIR)

    # 输出最终报告
    print("\n" + "=" * 60)
    print("最终分析报告")
    print("=" * 60)
    print(f"样本量: {len(df)}")
    print(f"Spearman 相关系数: {stat_results['rho']:.4f} (p={stat_results['p_spearman']:.2e})")
    print(f"Wilcoxon 检验 p-value: {stat_results['p_wilcox']:.2e}")
    print(f"游程检验 p-value: {stat_results['p_runs']:.2e}")
    print("\n模型性能 (RMSE):")
    best_model = min(forecast_results['rmse'], key=forecast_results['rmse'].get)
    for name, rmse in forecast_results['rmse'].items():
        print(f"  {name:15s}: {rmse:.4f} 分钟")
    print(f"\n最佳模型: {best_model} (RMSE = {forecast_results['rmse'][best_model]:.4f})")
    print("=" * 60)
    print(f"\n所有输出文件已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()