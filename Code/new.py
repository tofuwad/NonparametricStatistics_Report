# -*- coding: utf-8 -*-
"""
高级分析模块：状态解释 / 多步预测 / 因果发现 / 在线学习 / 可解释性
基于 run.py 的结果硬编码部分参数，确保严谨性与可复现性。
修复了在线学习中的数值溢出问题。
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal
from sklearn.linear_model import LinearRegression, Lasso, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.feature_selection import mutual_info_regression
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox

# 可选依赖
try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    warnings.warn("hmmlearn 未安装，状态解释相关功能将不可用")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("shap 未安装，可解释性 SHAP 分析将跳过")

try:
    from pgmpy.estimators import HillClimbSearch, BicScore
    from pgmpy.models import BayesianModel
    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False
    warnings.warn("pgmpy 未安装，贝叶斯网络学习将跳过")

# 设置 matplotlib 中文字体，避免警告
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# 路径
data_path = 'Data/faithful.csv'
output_dir = 'Output'
os.makedirs(output_dir, exist_ok=True)

# 读取数据
df = pd.read_csv(data_path)
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("=" * 70)
print("高级分析：状态解释 / 多步预测 / 因果发现 / 在线学习 / 可解释性")
print(f"样本量: {len(df)}")
print("=" * 70)

# ---------- 硬编码 run.py 中的关键结果 ----------
OPTIMAL_KMEANS_K = 2
OPTIMAL_GMM_K = 2
OPTIMAL_HMM_STATES = 3
R2_CV_MEAN = 0.8016
LINEAR_AIC = 393.02
LINEAR_BIC = 400.23

print(f"硬编码参数: KMeans k={OPTIMAL_KMEANS_K}, GMM k={OPTIMAL_GMM_K}, HMM 状态数={OPTIMAL_HMM_STATES}")

# =============================================================================
# 方向2：状态空间的深层解释与验证 (基于 HMM)
# =============================================================================
def direction2_state_interpretation(df):
    print("\n" + "=" * 70)
    print("方向2：状态空间的深层解释与验证")
    print("=" * 70)

    if not HMM_AVAILABLE:
        print("hmmlearn 不可用，跳过方向2")
        return

    X = df[['eruptions', 'waiting']].values
    hmm = GaussianHMM(n_components=OPTIMAL_HMM_STATES, covariance_type='full',
                      random_state=42, n_iter=100)
    hmm.fit(X)
    states = hmm.predict(X)
    df['hmm_state'] = states

    # 按喷发时长均值排序，赋予语义标签
    means = hmm.means_[:, 0]
    order = np.argsort(means)                 # 升序: 短 -> 中 -> 长
    state_names = ['短喷发组', '中喷发组', '长喷发组']
    state_mapping = {old: state_names[idx] for idx, old in enumerate(order)}
    df['state_label'] = df['hmm_state'].map(state_mapping)

    # 统计描述
    print("\n各状态统计描述 (按喷发时长排序):")
    for label in state_names:
        sub = df[df['state_label'] == label]
        if len(sub) == 0:
            continue
        print(f"\n{label} (n={len(sub)})")
        print(f"  喷发时长: mean={sub['eruptions'].mean():.2f}, std={sub['eruptions'].std():.2f}")
        print(f"  等待时间: mean={sub['waiting'].mean():.2f}, std={sub['waiting'].std():.2f}")

    # Kruskal-Wallis 检验
    groups = [df[df['state_label'] == label]['eruptions'].values for label in state_names if len(df[df['state_label'] == label]) > 0]
    if len(groups) >= 2:
        h_stat, p_val = kruskal(*groups)
        print(f"\nKruskal-Wallis 检验 (喷发时长): H={h_stat:.4f}, p={p_val:.2e}")
    else:
        print("\n状态数不足，跳过 Kruskal-Wallis 检验")

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 状态序列图
    ax = axes[0, 0]
    state_codes = df['state_label'].map({name: i for i, name in enumerate(state_names)})
    ax.fill_between(df.index, 0, state_codes, alpha=0.6, step='mid', color='steelblue')
    ax.set_ylim(-0.1, OPTIMAL_HMM_STATES - 0.9)
    ax.set_yticks(range(OPTIMAL_HMM_STATES))
    ax.set_yticklabels(state_names)
    ax.set_title("HMM 隐状态序列 (全局解码)")
    ax.set_xlabel("观测序号")
    ax.grid(True, alpha=0.3)

    # 转移概率矩阵
    ax = axes[0, 1]
    transmat = hmm.transmat_
    im = ax.imshow(transmat, cmap='Blues', vmin=0, vmax=1)
    for i in range(OPTIMAL_HMM_STATES):
        for j in range(OPTIMAL_HMM_STATES):
            ax.text(j, i, f"{transmat[i, j]:.3f}", ha='center', va='center', fontsize=10)
    ax.set_xticks(range(OPTIMAL_HMM_STATES))
    ax.set_yticks(range(OPTIMAL_HMM_STATES))
    ax.set_xticklabels(state_names)
    ax.set_yticklabels(state_names)
    ax.set_title("状态转移概率矩阵")
    plt.colorbar(im, ax=ax)

    # 各状态喷发时长分布
    ax = axes[1, 0]
    colors = sns.color_palette("husl", OPTIMAL_HMM_STATES)
    for i, label in enumerate(state_names):
        data = df[df['state_label'] == label]['eruptions']
        if len(data) > 0:
            ax.hist(data, bins=20, alpha=0.5, density=True, color=colors[i],
                    label=f"{label} (μ={data.mean():.2f})")
    ax.set_xlabel("喷发时长 (分钟)")
    ax.set_ylabel("密度")
    ax.set_title("各状态下的喷发时长分布")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 各状态等待时间分布
    ax = axes[1, 1]
    for i, label in enumerate(state_names):
        data = df[df['state_label'] == label]['waiting']
        if len(data) > 0:
            ax.hist(data, bins=20, alpha=0.5, density=True, color=colors[i],
                    label=f"{label} (μ={data.mean():.1f})")
    ax.set_xlabel("等待时间 (分钟)")
    ax.set_ylabel("密度")
    ax.set_title("各状态下的等待时间分布")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'advanced_state_interpretation.png'), dpi=150)
    plt.close()
    print("已保存: advanced_state_interpretation.png")

    # 状态停留时间分布
    print("\n状态停留时间分布 (单位：次观测):")
    for state_idx in range(OPTIMAL_HMM_STATES):
        runs = []
        cnt = 0
        for s in states:
            if s == state_idx:
                cnt += 1
            else:
                if cnt > 0:
                    runs.append(cnt)
                    cnt = 0
        if cnt > 0:
            runs.append(cnt)
        if runs:
            print(f"  {state_names[state_idx]}: mean={np.mean(runs):.2f}, median={np.median(runs):.0f}, max={max(runs)}")
        else:
            print(f"  {state_names[state_idx]}: 无持续段")

# =============================================================================
# 方向3：多步预测与递归预测 (仅使用喷发时长自回归)
# =============================================================================
def direction3_multistep_forecast(df):
    print("\n" + "=" * 70)
    print("方向3：多步预测与递归预测 (自回归模型)")
    print("=" * 70)

    # 构造自回归特征：使用过去3期的 eruptions
    df_ar = df[['eruptions']].copy()
    max_lag = 3
    for lag in range(1, max_lag + 1):
        df_ar[f'lag_{lag}'] = df_ar['eruptions'].shift(lag)
    df_ar = df_ar.dropna().reset_index(drop=True)

    X = df_ar[[f'lag_{l}' for l in range(1, max_lag+1)]].values
    y = df_ar['eruptions'].values

    n = len(df_ar)
    train_size = int(0.8 * n)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model_ar = LinearRegression().fit(X_train, y_train)

    max_step = 10
    recursive_rmse = []
    for step in range(1, max_step + 1):
        preds = []
        trues = []
        for i in range(len(X_test) - step + 1):
            # 初始历史窗口：使用真实值构造
            if i == 0:
                hist = list(y_test[:max_lag])
            else:
                start_real = i
                if start_real >= max_lag:
                    hist = list(y_test[start_real - max_lag:start_real])
                else:
                    hist = list(y_train[-(max_lag - start_real):]) + list(y_test[:start_real])
            # 递归预测 step 步
            for t in range(step):
                if len(hist) >= max_lag:
                    X_step = np.array([hist[-max_lag:]]).reshape(1, -1)
                else:
                    X_step = np.zeros((1, max_lag))
                next_val = model_ar.predict(X_step)[0]
                hist.append(next_val)
            pred_step = hist[-1]
            true_step = y_test[i + step - 1]
            preds.append(pred_step)
            trues.append(true_step)
        if len(preds) > 0:
            rmse = np.sqrt(mean_squared_error(trues, preds))
            recursive_rmse.append(rmse)
        else:
            recursive_rmse.append(np.nan)

    # 直接多步预测
    direct_rmse = []
    for step in range(1, max_step + 1):
        df_step = df[['eruptions']].copy()
        df_step['target'] = df_step['eruptions'].shift(-step)
        for lag in range(1, max_lag+1):
            df_step[f'lag_{lag}'] = df_step['eruptions'].shift(lag)
        df_step = df_step.dropna().reset_index(drop=True)
        X_step = df_step[[f'lag_{l}' for l in range(1, max_lag+1)]].values
        y_step = df_step['target'].values
        split = int(0.8 * len(df_step))
        X_train_step, X_test_step = X_step[:split], X_step[split:]
        y_train_step, y_test_step = y_step[:split], y_step[split:]
        model = LinearRegression().fit(X_train_step, y_train_step)
        preds = model.predict(X_test_step)
        rmse = np.sqrt(mean_squared_error(y_test_step, preds))
        direct_rmse.append(rmse)

    # 绘图
    plt.figure(figsize=(12, 7))
    steps = range(1, max_step+1)
    plt.plot(steps, direct_rmse, 'bo-', label='直接多步预测 (每步单独训练)')
    plt.plot(steps, recursive_rmse, 'rs--', label='递归多步预测 (AR(3) 递归)')
    plt.xlabel('预测步数')
    plt.ylabel('RMSE (分钟)')
    plt.title('多步预测性能比较 (仅使用喷发时长自回归)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multistep_forecast.png'), dpi=150)
    plt.close()
    print("已保存: multistep_forecast.png")
    print("直接多步预测 RMSE:", [f"{x:.4f}" for x in direct_rmse])
    print("递归多步预测 RMSE:", [f"{x:.4f}" if not np.isnan(x) else "NaN" for x in recursive_rmse])

# =============================================================================
# 方向5：因果发现与干预分析
# =============================================================================
def direction5_causal_discovery(df):
    print("\n" + "=" * 70)
    print("方向5：因果发现与干预分析")
    print("=" * 70)

    # Granger 因果检验
    print("\n--- Granger 因果检验 (滞后 1~5) ---")
    data_gc = df[['eruptions', 'waiting']].values
    try:
        gc_res = grangercausalitytests(data_gc, maxlag=5, verbose=False)
        for lag in range(1, 6):
            f_stat = gc_res[lag][0]['ssr_ftest'][0]
            p_val = gc_res[lag][0]['ssr_ftest'][1]
            print(f"  滞后 {lag}: waiting → eruptions: F={f_stat:.3f}, p={p_val:.4f}")
    except Exception as e:
        print(f"  Granger 检验失败: {e}")

    # 互信息延迟曲线
    print("\n--- 互信息延迟曲线 ---")
    max_lag = 10
    mi_wait_to_eru = []
    mi_eru_to_wait = []
    for lag in range(1, max_lag + 1):
        X_lag = df['waiting'].shift(lag).dropna().values.reshape(-1, 1)
        y = df['eruptions'].iloc[lag:].values
        mi = mutual_info_regression(X_lag, y)[0]
        mi_wait_to_eru.append(mi)
        X_lag2 = df['eruptions'].shift(lag).dropna().values.reshape(-1, 1)
        y2 = df['waiting'].iloc[lag:].values
        mi2 = mutual_info_regression(X_lag2, y2)[0]
        mi_eru_to_wait.append(mi2)

    plt.figure(figsize=(8, 5))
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

    # 贝叶斯网络 (可选)
    if PGMPY_AVAILABLE:
        print("\n--- 贝叶斯网络结构学习 (离散化数据) ---")
        df_disc = df.copy()
        df_disc['eruptions_cat'] = pd.cut(df_disc['eruptions'], bins=3, labels=['short', 'medium', 'long'])
        df_disc['waiting_cat'] = pd.cut(df_disc['waiting'], bins=3, labels=['short', 'medium', 'long'])
        data_disc = df_disc[['eruptions_cat', 'waiting_cat']].dropna()
        try:
            hc = HillClimbSearch(data_disc)
            best_model = hc.estimate(scoring_method=BicScore(data_disc))
            print("  学习到的有向边:", best_model.edges())
            # 可视化 (需要 graphviz)
            from pgmpy.plotting import NetworkPlot
            plot = NetworkPlot(best_model)
            plot.plot()
            plt.savefig(os.path.join(output_dir, 'bayesian_network.png'), dpi=150)
            plt.close()
            print("已保存: bayesian_network.png")
        except Exception as e:
            print(f"  贝叶斯网络学习失败: {e}")
    else:
        print("\npgmpy 未安装，跳过贝叶斯网络学习")

# =============================================================================
# 方向7：在线学习与自适应预测 (修复数值溢出)
# =============================================================================
def direction7_online_learning(df):
    print("\n" + "=" * 70)
    print("方向7：在线学习与自适应预测")
    print("=" * 70)

    # 构造数据: 使用 waiting 预测 eruptions_next
    df_lag = df.copy()
    df_lag['eruptions_next'] = df_lag['eruptions'].shift(-1)
    df_lag = df_lag.dropna().reset_index(drop=True)
    X = df_lag[['waiting']].values.astype(float)
    y = df_lag['eruptions_next'].values.astype(float)

    n = len(X)
    INIT_TRAIN = 180
    if n <= INIT_TRAIN:
        print(f"样本量不足，无法进行在线学习 (需要 > {INIT_TRAIN})")
        return

    # 标准化：仅基于初始训练集
    scaler = StandardScaler()
    X_train_init = X[:INIT_TRAIN]
    scaler.fit(X_train_init)
    X_scaled = scaler.transform(X)   # 所有数据都用同一标准化器
    # 注意：y 不需要标准化，因为预测目标是原尺度

    # ---------- RLS (递归最小二乘) ----------
    class RLS:
        def __init__(self, n_features, lambda_=0.99, delta=100.0):
            self.lambda_ = lambda_
            self.P = np.eye(n_features) * delta
            self.w = np.zeros((n_features, 1))
        def update(self, x, y):
            x = x.reshape(-1, 1)
            gain = self.P @ x / (self.lambda_ + x.T @ self.P @ x)
            self.w = self.w + gain * (y - x.T @ self.w)
            self.P = (self.P - gain @ x.T @ self.P) / self.lambda_
        def predict(self, x):
            return float(x.reshape(1, -1) @ self.w)

    rls = RLS(n_features=1, lambda_=0.99, delta=10.0)
    for i in range(INIT_TRAIN):
        rls.update(X_scaled[i], y[i])
    preds_rls = []
    for i in range(INIT_TRAIN, n):
        pred = rls.predict(X_scaled[i])
        preds_rls.append(pred)
        rls.update(X_scaled[i], y[i])

    # ---------- SGDRegressor (在线梯度下降) ----------
    sgd = SGDRegressor(loss='squared_error', learning_rate='constant',
                       eta0=0.001, max_iter=1, random_state=42)
    # 初始 warm-up: 使用 partial_fit 逐一训练
    for i in range(INIT_TRAIN):
        sgd.partial_fit(X_scaled[i:i+1], [y[i]])
    preds_sgd = []
    for i in range(INIT_TRAIN, n):
        pred = sgd.predict(X_scaled[i:i+1])[0]
        preds_sgd.append(pred)
        sgd.partial_fit(X_scaled[i:i+1], [y[i]])

    # ---------- 滚动批量 Lasso (标准化已在循环内进行，但为公平比较，也使用标准化后的特征) ----------
    preds_lasso = []
    for i in range(INIT_TRAIN, n):
        X_train = X_scaled[:i]   # 已标准化
        y_train = y[:i]
        X_test = X_scaled[i:i+1]
        lasso = Lasso(alpha=0.01, random_state=42, max_iter=5000)
        lasso.fit(X_train, y_train)
        preds_lasso.append(lasso.predict(X_test)[0])

    actuals = y[INIT_TRAIN:]
    rmse_rls = np.sqrt(mean_squared_error(actuals, preds_rls))
    rmse_sgd = np.sqrt(mean_squared_error(actuals, preds_sgd))
    rmse_lasso = np.sqrt(mean_squared_error(actuals, preds_lasso))

    print(f"\n在线学习方法性能 (测试集大小={len(actuals)}):")
    print(f"  RLS (遗忘因子0.99): RMSE = {rmse_rls:.4f}")
    print(f"  SGD (学习率0.001): RMSE = {rmse_sgd:.4f}")
    print(f"  滚动批量 Lasso: RMSE = {rmse_lasso:.4f}")

    # 可视化
    plt.figure(figsize=(14, 6))
    t_vals = range(INIT_TRAIN, n)
    plt.plot(t_vals, actuals, 'k-', lw=1.5, label='实际值')
    plt.plot(t_vals, preds_rls, 'r--', alpha=0.7, label=f'RLS (RMSE={rmse_rls:.3f})')
    plt.plot(t_vals, preds_sgd, 'g-.', alpha=0.7, label=f'SGD (RMSE={rmse_sgd:.3f})')
    plt.plot(t_vals, preds_lasso, 'b:', alpha=0.7, label=f'Lasso (RMSE={rmse_lasso:.3f})')
    plt.xlabel('时间步 (观测序号)')
    plt.ylabel('下次喷发时长 (分钟)')
    plt.title('在线学习 vs 滚动批量 Lasso')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'online_learning.png'), dpi=150)
    plt.close()
    print("已保存: online_learning.png")

# =============================================================================
# 方向10：可解释性分析
# =============================================================================
def direction10_explainability(df):
    print("\n" + "=" * 70)
    print("方向10：可解释性分析")
    print("=" * 70)

    # 构造与 run.py 完全相同的特征集
    df_lag = df.copy()
    df_lag['eruptions_next'] = df_lag['eruptions'].shift(-1)
    df_lag = df_lag.dropna().reset_index(drop=True)
    df_lag['waiting_sq'] = df_lag['waiting'] ** 2
    df_lag['eruptions_sq'] = df_lag['eruptions'] ** 2
    df_lag['waiting_x_eruptions'] = df_lag['waiting'] * df_lag['eruptions']
    df_lag['waiting_diff'] = df_lag['waiting'].diff().fillna(0)
    df_lag['eruptions_diff'] = df_lag['eruptions'].diff().fillna(0)
    for w in [3, 5]:
        df_lag[f'waiting_roll_mean_{w}'] = df_lag['waiting'].rolling(w, min_periods=1).mean()
        df_lag[f'eruptions_roll_mean_{w}'] = df_lag['eruptions'].rolling(w, min_periods=1).mean()
        df_lag[f'waiting_roll_std_{w}'] = df_lag['waiting'].rolling(w, min_periods=1).std().fillna(0)

    feature_cols = ['waiting', 'eruptions', 'waiting_sq', 'eruptions_sq', 'waiting_x_eruptions',
                    'waiting_diff', 'eruptions_diff', 'waiting_roll_mean_3', 'eruptions_roll_mean_3',
                    'waiting_roll_std_3', 'waiting_roll_mean_5', 'eruptions_roll_mean_5']
    X_full = df_lag[feature_cols].values
    y = df_lag['eruptions_next'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    lasso = Lasso(alpha=0.01, random_state=42, max_iter=5000)
    lasso.fit(X_scaled, y)

    coef_abs = np.abs(lasso.coef_)
    importance = pd.DataFrame({'feature': feature_cols, 'coef_abs': coef_abs}).sort_values('coef_abs', ascending=False)
    print("\nLasso 特征重要性 (绝对值系数):")
    print(importance.to_string(index=False))

    plt.figure(figsize=(12, 6))
    plt.barh(importance['feature'], importance['coef_abs'], color='steelblue')
    plt.xlabel('系数绝对值')
    plt.title('Lasso 特征重要性 (预测下次喷发时长)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lasso_feature_importance.png'), dpi=150)
    plt.close()
    print("已保存: lasso_feature_importance.png")

    if SHAP_AVAILABLE:
        print("\n计算 SHAP 值 (使用前 100 个样本)...")
        try:
            explainer = shap.Explainer(lasso, X_scaled, feature_names=feature_cols)
            shap_values = explainer(X_scaled[:100])
            shap.summary_plot(shap_values, X_scaled[:100], feature_names=feature_cols, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'shap_summary.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print("已保存: shap_summary.png")
        except Exception as e:
            print(f"SHAP 计算失败: {e}")
    else:
        print("\nshap 未安装，跳过 SHAP 分析")

    if HMM_AVAILABLE:
        X_hmm = df[['eruptions', 'waiting']].values
        hmm = GaussianHMM(n_components=OPTIMAL_HMM_STATES, covariance_type='full', random_state=42)
        hmm.fit(X_hmm)
        transmat = hmm.transmat_
        means = hmm.means_[:, 0]
        order = np.argsort(means)
        state_names = ['短喷发组', '中喷发组', '长喷发组']
        ordered_names = [state_names[i] for i in order]
        plt.figure(figsize=(8, 6))
        sns.heatmap(transmat, annot=True, fmt='.3f', cmap='Blues',
                    xticklabels=ordered_names, yticklabels=ordered_names)
        plt.title('HMM 状态转移概率 (符号化解释)')
        plt.xlabel('下一状态')
        plt.ylabel('当前状态')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'hmm_transmat_symbolic.png'), dpi=150)
        plt.close()
        print("已保存: hmm_transmat_symbolic.png")

# =============================================================================
# 运行所有方向
# =============================================================================
if __name__ == "__main__":
    direction2_state_interpretation(df)
    direction3_multistep_forecast(df)
    direction5_causal_discovery(df)
    direction7_online_learning(df)
    direction10_explainability(df)
    print("\n所有高级分析完成！图表已保存至:", output_dir)