import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("智能手机功耗预测模型 - 多元线性回归分析")
print("=" * 80)


warnings.filterwarnings('ignore')

print("=" * 80)
print("智能手机功耗预测模型 - 多元线性回归分析")
print("=" * 80)

print("\n[1] 加载数据...")

USE_ALL_CSV = True

SPECIFIC_FILES = [
    '72deadc7f8553ef1_20220412_dynamic_processed.csv',
            ]

DATA_FOLDER = 'data'  

def load_multiple_csv():
    """加载并合并多个CSV文件"""   
    if USE_ALL_CSV:
        
        csv_files = glob.glob('*.csv')
        print(f"检测到当前目录下的CSV文件: {len(csv_files)} 个")
        for f in csv_files:
            print(f"  - {f}")
    elif SPECIFIC_FILES:
       
        csv_files = [f for f in SPECIFIC_FILES if os.path.exists(f)]
        print(f"手动指定了 {len(csv_files)} 个文件")
    else:
        if os.path.exists(DATA_FOLDER):
            csv_files = glob.glob(f'{DATA_FOLDER}/*.csv')
            print(f"从文件夹 '{DATA_FOLDER}' 找到 {len(csv_files)} 个CSV文件")
        else:
            print(f"文件夹 '{DATA_FOLDER}' 不存在，请检查路径")
            return None

    if not csv_files:
        print("错误：没有找到任何CSV文件！")
        return None

    df_list = []
    for file in csv_files:
        try:
            print(f"  正在读取: {file}")
            temp_df = pd.read_csv(file)
            print(f"    -> {len(temp_df)} 行 × {len(temp_df.columns)} 列")
            df_list.append(temp_df)
        except Exception as e:
            print(f"    -> 读取失败: {e}")

    if not df_list:
        print("错误：没有成功读取任何文件！")
        return None

    if len(df_list) > 1:
        df = pd.concat(df_list, ignore_index=True)
        print(f"\n✓ 合并完成！")
        print(f"  总数据量: {len(df)} 行 × {len(df.columns)} 列")
    else:
        df = df_list[0]
        print(f"\n✓ 只有1个文件，无需合并")
        print(f"  数据量: {len(df)} 行 × {len(df.columns)} 列")

    if len(df.columns) != len(set(df.columns)):
        print("\n⚠ 警告：存在重复列名，正在处理...")
        cols = pd.Series(df.columns)
        for dup in cols[cols.duplicated()].unique():
            cols[cols[cols == dup].index.values.tolist()] = [dup + '_' + str(i) if i != 0 else dup for i in
                                                             range(sum(cols == dup))]
        df.columns = cols
        print("  重复列名已处理")

    return df


df = load_multiple_csv()

if df is None:
    print("数据加载失败，程序退出")
    exit()

print("\n[2] 数据预处理...")

missing = df.isnull().sum()
print(f"缺失值统计: {missing[missing > 0].sum()} 个缺失值")

if 'battery_power' in df.columns:
    df = df[df['battery_power'] > 0]
    print(f"剔除无效功耗数据后剩余: {len(df)} 行")

if 'battery_power' in df.columns:
    mean_power = df['battery_power'].mean()
    std_power = df['battery_power'].std()
    df = df[df['battery_power'] <= mean_power + 3 * std_power]
    print(f"剔除功耗异常值后剩余: {len(df)} 行")

print("\n[3] 特征工程...")

feature_cols = []

if 'cpu_usage' in df.columns:
    feature_cols.append('cpu_usage')
if 'cpu_temperature' in df.columns:
    feature_cols.append('cpu_temperature')

freq_cols = [col for col in df.columns if 'frequency_core' in col]
if freq_cols:
    df['avg_frequency'] = df[freq_cols].mean(axis=1)
    feature_cols.append('avg_frequency')
    print(f"发现 {len(freq_cols)} 个核心频率特征，已合并为平均频率")

if 'bright_level' in df.columns:
    feature_cols.append('bright_level')
if 'screen_on_time' in df.columns:
    feature_cols.append('screen_on_time')

if 'wifi_rx' in df.columns:
    feature_cols.append('wifi_rx')
if 'wifi_tx' in df.columns:
    feature_cols.append('wifi_tx')
if 'mobile_rx' in df.columns:
    feature_cols.append('mobile_rx')
if 'mobile_tx' in df.columns:
    feature_cols.append('mobile_tx')

if 'gps_status' in df.columns:
    feature_cols.append('gps_status')
if 'bluetooth' in df.columns:
    feature_cols.append('bluetooth')

if 'ram_usage' in df.columns:
    feature_cols.append('ram_usage')

target_col = 'battery_power' if 'battery_power' in df.columns else None

print(f"选择的特征: {feature_cols}")
print(f"目标变量: {target_col}")

if 'bright_level' in df.columns:
    df['brightness_log'] = np.log1p(df['bright_level'])
    feature_cols.append('brightness_log')

if 'cpu_usage' in df.columns and 'avg_frequency' in df.columns:
    df['cpu_interaction'] = df['cpu_usage'] * df['avg_frequency']
    feature_cols.append('cpu_interaction')

if 'wifi_rx' in df.columns and 'wifi_tx' in df.columns:
    df['wifi_total'] = df['wifi_rx'] + df['wifi_tx']
    feature_cols.append('wifi_total')
    if 'wifi_rx' in feature_cols:
        feature_cols.remove('wifi_rx')
    if 'wifi_tx' in feature_cols:
        feature_cols.remove('wifi_tx')

if 'mobile_rx' in df.columns and 'mobile_tx' in df.columns:
    df['mobile_total'] = df['mobile_rx'] + df['mobile_tx']
    feature_cols.append('mobile_total')
    if 'mobile_rx' in feature_cols:
        feature_cols.remove('mobile_rx')
    if 'mobile_tx' in feature_cols:
        feature_cols.remove('mobile_tx')

if 'network_mode' in df.columns:
    df['is_wifi'] = (df['network_mode'] == 1).astype(int)
    feature_cols.append('is_wifi')
if 'screen_status' in df.columns:
    feature_cols.append('screen_status')

print(f"特征工程后特征数: {len(feature_cols)}")

print("\n[4] 准备训练数据...")

X = df[feature_cols].copy()
y = df[target_col].copy()

X = X.fillna(X.median())

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

print(f"特征矩阵形状: {X.shape}")
print(f"目标变量形状: {y.shape}")

print("\n[5] 划分训练集和测试集...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"训练集: {len(X_train)} 样本")
print(f"测试集: {len(X_test)} 样本")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n[6] 训练多元线性回归模型...")

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

alphas = [0.001, 0.01, 0.1, 1, 10, 100]
ridge_best = None
best_score = -np.inf
for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)
    score = ridge.score(X_test_scaled, y_test)
    if score > best_score:
        best_score = score
        ridge_best = ridge

lasso = Lasso(alpha=0.001, max_iter=10000)
lasso.fit(X_train_scaled, y_train)

print("\n[7] 模型评估...")


def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    results = {
        'model': name,
        'train_r2': r2_score(y_train, y_train_pred),
        'test_r2': r2_score(y_test, y_test_pred),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'test_mae': mean_absolute_error(y_test, y_test_pred),
        'test_mape': mean_absolute_percentage_error(y_test, y_test_pred)
    }
    return results, y_test_pred


results = []
res_lr, pred_lr = evaluate_model(lr, X_train_scaled, X_test_scaled, y_train, y_test, "线性回归")
results.append(res_lr)

res_ridge, pred_ridge = evaluate_model(ridge_best, X_train_scaled, X_test_scaled, y_train, y_test, "岭回归")
results.append(res_ridge)

res_lasso, pred_lasso = evaluate_model(lasso, X_train_scaled, X_test_scaled, y_train, y_test, "Lasso回归")
results.append(res_lasso)

print("\n" + "=" * 80)
print("模型评估结果")
print("=" * 80)
result_df = pd.DataFrame(results)
print(result_df.to_string(index=False))

print("\n[8] 特征重要性分析...")

coefficients = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': lr.coef_,
    'abs_coefficient': np.abs(lr.coef_)
}).sort_values('abs_coefficient', ascending=False)

print("\n特征系数排名（线性回归）:")
print(coefficients.to_string(index=False))

ridge_coef = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': ridge_best.coef_,
    'abs_coefficient': np.abs(ridge_best.coef_)
}).sort_values('abs_coefficient', ascending=False)

print("\n特征系数排名（岭回归）:")
print(ridge_coef.to_string(index=False))

lasso_selected = [feature_cols[i] for i in range(len(feature_cols)) if lasso.coef_[i] != 0]
print(f"\nLasso回归选中的特征 ({len(lasso_selected)}个):")
print(lasso_selected)

print("\n[9] 共线性诊断...")

from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm


def calculate_vif(X):
    """
    计算方差膨胀因子（VIF）
    修复了数组长度不一致的问题
    """
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X)

    X_with_const = sm.add_constant(X)

    vif_data = []
    valid_features = []

    for i in range(1, X_with_const.shape[1]):
        try:
            vif_value = variance_inflation_factor(X_with_const.values, i)
            if np.isfinite(vif_value):
                vif_data.append(vif_value)
                valid_features.append(X.columns[i - 1])
            else:
                print(f"警告: 特征 '{X.columns[i - 1]}' 的VIF值为无穷大，已跳过")
        except Exception as e:
            print(f"警告: 计算特征 '{X.columns[i - 1]}' 的VIF时出错: {e}")

    if len(valid_features) != len(vif_data):
        print(f"警告: 特征数({len(valid_features)})与VIF数({len(vif_data)})不一致")

    vif_df = pd.DataFrame({
        'feature': valid_features,
        'VIF': vif_data
    }).sort_values('VIF', ascending=False)

    return vif_df


print("正在计算VIF，请稍候...")
vif_df = calculate_vif(X)

if len(vif_df) > 0:
    print("\n方差膨胀因子 (VIF) - 共线性诊断:")
    print(vif_df.to_string(index=False))

    high_vif = vif_df[vif_df['VIF'] > 10]
    if len(high_vif) > 0:
        print(f"\n警告: 发现 {len(high_vif)} 个特征存在严重共线性 (VIF > 10):")
        print(high_vif.to_string(index=False))
    else:
        print("\n✓ 未发现严重共线性特征 (所有VIF ≤ 10)")
else:
    print("无法计算VIF，可能是数据问题")

print("\n[10] 残差分析...")

residuals = y_test - pred_lr

print("\n残差统计:")
print(f"残差均值: {residuals.mean():.4f}")
print(f"残差标准差: {residuals.std():.4f}")
print(f"残差偏度: {residuals.skew():.4f}")
print(f"残差峰度: {residuals.kurtosis():.4f}")

from scipy import stats

if len(residuals) > 5000:
    residuals_sample = residuals.sample(5000, random_state=42)
else:
    residuals_sample = residuals

try:
    shapiro_stat, shapiro_p = stats.shapiro(residuals_sample)
    print(f"\nShapiro-Wilk正态性检验: p-value = {shapiro_p:.4f}")
    if shapiro_p > 0.05:
        print("残差服从正态分布 (p > 0.05)")
    else:
        print("残差不服从正态分布 (p < 0.05)")
except Exception as e:
    print(f"正态性检验失败: {e}")

print("\n[11] 生成诊断图...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].scatter(y_test, pred_lr, alpha=0.5, s=1)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('真实功耗 (mW)')
axes[0, 0].set_ylabel('预测功耗 (mW)')
axes[0, 0].set_title(f'预测值 vs 真实值\nR² = {res_lr["test_r2"]:.4f}')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].scatter(pred_lr, residuals, alpha=0.5, s=1)
axes[0, 1].axhline(y=0, color='r', linestyle='--')
axes[0, 1].set_xlabel('预测值 (mW)')
axes[0, 1].set_ylabel('残差 (mW)')
axes[0, 1].set_title('残差图')
axes[0, 1].grid(True, alpha=0.3)

try:
    stats.probplot(residuals_sample, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title('Q-Q图 (正态性检验)')
    axes[0, 2].grid(True, alpha=0.3)
except:
    axes[0, 2].text(0.5, 0.5, 'Q-Q图生成失败', ha='center', va='center')
    axes[0, 2].set_title('Q-Q图 (无法生成)')

axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=0, color='r', linestyle='--')
axes[1, 0].set_xlabel('残差 (mW)')
axes[1, 0].set_ylabel('频数')
axes[1, 0].set_title('残差分布')
axes[1, 0].grid(True, alpha=0.3)

if len(coefficients) > 0:
    top_features = coefficients.head(10)
    axes[1, 1].barh(top_features['feature'], top_features['coefficient'])
    axes[1, 1].set_xlabel('系数值')
    axes[1, 1].set_title('Top 10 特征系数')
    axes[1, 1].grid(True, alpha=0.3)

if len(vif_df) > 0:
    top_vif = vif_df.head(10)
    axes[1, 2].barh(top_vif['feature'], top_vif['VIF'])
    axes[1, 2].axvline(x=10, color='r', linestyle='--', label='VIF=10阈值')
    axes[1, 2].set_xlabel('VIF值')
    axes[1, 2].set_title('Top 10 特征VIF值')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_diagnosis.png', dpi=150, bbox_inches='tight')
print("\n诊断图已保存为 'model_diagnosis.png'")
plt.show()

print("\n" + "=" * 80)
print("模型总结")
print("=" * 80)

if res_ridge['test_r2'] > res_lr['test_r2']:
    best_model = ridge_best
    best_model_name = "岭回归"
    best_mape = res_ridge['test_mape']
    best_r2 = res_ridge['test_r2']
    best_rmse = res_ridge['test_rmse']
else:
    best_model = lr
    best_model_name = "线性回归"
    best_mape = res_lr['test_mape']
    best_r2 = res_lr['test_r2']
    best_rmse = res_lr['test_rmse']

print(f"\n最佳模型: {best_model_name}")
print(f"测试集 R²: {best_r2:.4f}")
print(f"测试集 MAPE: {best_mape:.2%}")
print(f"测试集 RMSE: {best_rmse:.2f} mW")

print("\n最终模型公式:")
print(f"功耗 = {best_model.intercept_:.4f}")
for i, feat in enumerate(feature_cols):
    if i < len(best_model.coef_):
        coef = best_model.coef_[i]
        if abs(coef) > 1e-6:
            print(f"      + ({coef:.4f}) × {feat}")

print("\n" + "=" * 80)
print("分析完成！")
print("\n[13] 正在生成标准统计学分析报告图片...")

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt

X_train_sm = sm.add_constant(X_train)
ols_model = sm.OLS(y_train, X_train_sm).fit()

table_data = []

std_y = y_train.std()

for i, feature in enumerate(X_train_sm.columns):
    b = ols_model.params[i]
    se = ols_model.bse[i]

    t_val = ols_model.tvalues[i]
    p_val = ols_model.pvalues[i]

    if p_val < 0.01:
        p_str = f"{p_val:.3f}**"
    elif p_val < 0.05:
        p_str = f"{p_val:.3f}*"
    else:
        p_str = f"{p_val:.3f}"

    if feature == 'const':
        feature_name = '常数'
        beta_str = '-'
        vif_str = '-'
        tol_str = '-'
    else:
        feature_name = feature
        std_x = X_train[feature].std()
        beta = b * (std_x / std_y)
        beta_str = f"{beta:.3f}"

        try:
            vif = variance_inflation_factor(X_train_sm.values, i)
            if np.isfinite(vif):
                vif_str = f"{vif:.3f}"
                tol_str = f"{(1 / vif):.3f}"
            else:
                vif_str = '-'
                tol_str = '-'
        except:
            vif_str = '-'
            tol_str = '-'

    table_data.append([
        feature_name,
        f"{b:.3f}",
        f"{se:.3f}",
        beta_str,
        f"{t_val:.3f}",
        p_str,
        vif_str,
        tol_str
    ])

n_obs = int(ols_model.nobs)
r_squared = ols_model.rsquared
adj_r_squared = ols_model.rsquared_adj
f_stat = ols_model.fvalue
f_p = ols_model.f_pvalue
df_model = int(ols_model.df_model)
df_resid = int(ols_model.df_resid)
dw_stat = durbin_watson(ols_model.resid)

f_p_str = f"{f_p:.3f}**" if f_p < 0.01 else (f"{f_p:.3f}*" if f_p < 0.05 else f"{f_p:.3f}")

fig, ax = plt.subplots(figsize=(12, len(table_data) * 0.5 + 4))
ax.axis('off')

columns = ['变量名称', 'B', '标准误', 'Beta', 't', 'p', 'VIF', '容忍度']

table = ax.table(cellText=table_data,
                 colLabels=columns,
                 cellLoc='center',
                 loc='center',
                 bbox=[0, 0.4, 1, 0.5])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)

for key, cell in table.get_celld().items():
    cell.set_edgecolor('black')
    cell.set_linewidth(0.5)
    if key[0] == 0:
        cell.set_text_props(weight='bold')

plt.text(0.5, 0.95, f'线性回归分析结果(n={n_obs})',
         horizontalalignment='center', fontsize=14, weight='bold', transform=ax.transAxes)

plt.plot([0, 1], [0.91, 0.91], color='black', lw=2, transform=ax.transAxes)
plt.plot([0, 1], [0.4, 0.4], color='black', lw=2, transform=ax.transAxes)

summary_text = (
    f"R²: {r_squared:.3f}\n"
    f"调整R²: {adj_r_squared:.3f}\n"
    f"F: F({df_model}, {df_resid}) = {f_stat:.3f}, p = {f_p_str}\n"
    f"D-W值: {dw_stat:.3f}\n"
    f"{'=' * 80}\n"
    f"备注：因变量 = {target_col}\n"
    f"*p<0.05 **p<0.01"
)

plt.text(0.05, 0.35, summary_text,
         horizontalalignment='left', verticalalignment='top',
         fontsize=11, linespacing=1.8, transform=ax.transAxes)

save_path = 'regression_analysis_report.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✓ SPSS风格的统计学表格已成功生成并保存为: '{save_path}'")
plt.show()

print("\n" + "=" * 80)
print("全部流程执行完毕！")