import yfinance as yf
import pandas as pd
import time
import matplotlib.pyplot as plt
import glob 
import os
import shutil
import numpy as np

# 自动检测并创建 FinRL 强制要求的 results 日志文件夹
os.makedirs('results', exist_ok=True)

from finrl.meta.preprocessor.preprocessors import FeatureEngineer
from finrl.agents.stablebaselines3.models import DRLEnsembleAgent
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

# ================= 核心修复：修补 FinRL Ensemble 源码 Bug =================
original_init = StockTradingEnv.__init__

def patched_init(self, *args, **kwargs):
    if 'num_stock_shares' not in kwargs:
        dim = kwargs.get('stock_dim', 2)
        kwargs['num_stock_shares'] = [0] * dim
    original_init(self, *args, **kwargs)

StockTradingEnv.__init__ = patched_init
# =======================================================================

# ================= 1. 全局配置参数 =================
TICKERS = ["NVDA", "MSFT"]
PERIOD = "2y" 
TECH_INDICATORS = ['macd', 'boll_ub', 'boll_lb', 'rsi_30', 'cci_30', 'dx_30', 'close_30_sma']
FUNDAMENTAL_INDICATORS = ['CapEx', 'ROA']
INITIAL_CAPITAL = 1000000

# ----------------- 数据流水线 -----------------
def fetch_fundamental_data(tickers):
    print(">>> [1/6] 正在拉取底层财务基本面数据...")
    fund_list = []
    for tic in tickers:
        try:
            stock = yf.Ticker(tic)
            df_fin = stock.get_financials(freq="quarterly").T
            if df_fin.empty:
                continue
            temp = pd.DataFrame(index=df_fin.index)
            temp['tic'] = tic
            
            net_inc_cols = [c for c in df_fin.columns if 'Net Income' in str(c) or 'NetIncome' in str(c)]
            assets_cols = [c for c in df_fin.columns if 'Total Assets' in str(c) or 'TotalAssets' in str(c)]
            capex_cols = [c for c in df_fin.columns if 'Capital Expenditure' in str(c) or 'CapEx' in str(c)]
            
            net_inc = df_fin[net_inc_cols[0]] if net_inc_cols else 0
            assets = df_fin[assets_cols[0]] if assets_cols else 1
            temp['CapEx'] = (df_fin[capex_cols[0]] / 1e9) if capex_cols else 0.0
            temp['ROA'] = net_inc / assets
            fund_list.append(temp)
        except Exception:
             pass
        time.sleep(1)
        
    df_fundamentals = pd.concat(fund_list).reset_index().rename(columns={'index': 'date'})
    df_fundamentals['date'] = pd.to_datetime(df_fundamentals['date']).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=45)
    return df_fundamentals

def fetch_price_data(tickers, period):
    print(">>> [2/6] 正在极速拉取高频量价数据...")
    df_price_raw = yf.download(tickers, period=period)
    df_price = df_price_raw.stack(level=1).rename_axis(['date', 'tic']).reset_index()
    df_price.columns = df_price.columns.str.lower()
    df_price['date'] = pd.to_datetime(df_price['date']).dt.tz_localize(None).dt.normalize()
    return df_price

def build_heterogeneous_dataset(df_price, df_fundamentals):
    print(">>> [3/6] 正在执行时空对齐与异构数据拼接...")
    merged_df = pd.merge(df_price, df_fundamentals, on=['date', 'tic'], how='outer')
    merged_df = merged_df.sort_values(['tic', 'date'])
    merged_df['CapEx'] = merged_df.groupby('tic')['CapEx'].ffill().bfill()
    merged_df['ROA'] = merged_df.groupby('tic')['ROA'].ffill().bfill()
    merged_df = merged_df.dropna(subset=['close']).reset_index(drop=True)
    return merged_df

def feature_engineering(df):
    print(">>> [4/6] 正在进行特征工程计算 (MACD, RSI 等)...")
    fe = FeatureEngineer(use_technical_indicator=True, tech_indicator_list=TECH_INDICATORS, use_vix=False, use_turbulence=True, user_defined_feature=False)
    df_processed = fe.preprocess_data(df)
    df_processed = df_processed.sort_values(['date', 'tic'])
    df_processed.index = df_processed['date'].factorize()[0]
    return df_processed

def sanitize_features_df(df: pd.DataFrame, feature_cols: list[str], clip_limit: float = 1e4) -> pd.DataFrame:
    """清理特征列中的 NaN / inf 与极端离群值，防止长步数训练发生数值爆炸"""
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            continue
        # 1. 将 +/-inf 转为 NaN，避免直接进入后续运算
        series = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        # 2. 按股票分组做前向/后向填充，剩余全空兜底为 0
        if "tic" in out.columns:
            series = series.groupby(out["tic"]).transform(lambda s: s.ffill().bfill())
        series = series.fillna(0.0)
        # 3. 极值裁剪，防止个别异常值把梯度/策略分布拉爆到 1e18 或 NaN
        out[col] = np.clip(series.to_numpy(dtype=np.float64), -clip_limit, clip_limit)

    # 4. 顺手校验价格列，确保没有非法值
    for pcol in ["open", "high", "low", "close"]:
        if pcol in out.columns:
            p = pd.to_numeric(out[pcol], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if "tic" in out.columns:
                p = p.groupby(out["tic"]).transform(lambda s: s.ffill().bfill())
            out[pcol] = p.fillna(0.0)

    return out
# ================= 核心集成训练逻辑 =================
def main():
    df_fund = fetch_fundamental_data(TICKERS)
    df_price = fetch_price_data(TICKERS, PERIOD)
    df_merged = build_heterogeneous_dataset(df_price, df_fund)
    final_data = feature_engineering(df_merged)
    all_features = TECH_INDICATORS + FUNDAMENTAL_INDICATORS
    final_data = sanitize_features_df(final_data, all_features, clip_limit=1e4)

 # ================= 快速调优模式开关 =================
    FAST_DEBUG = False        # True: 快速调试模式（几分钟出结果）；False: 完整回测模式（10万步挂机）
    DEBUG_STEPS = 2000         # 快速调试时的单模型步数（可改 3000 / 5000 / 10000）
    FULL_STEPS = 100000        # 完整回测时的单模型步数
    CAPEX_SCALE = 1e9          # CapEx 缩放系数（按十亿美元缩放，避免原始财报量级过大）
    REWARD_SCALING = 1e-6 if FAST_DEBUG else 1e-5  # 奖励缩放系数，缓解 critic_loss 量级失衡

    _steps = DEBUG_STEPS if FAST_DEBUG else FULL_STEPS
    timesteps_dict = {
        'a2c': _steps,
        'ppo': _steps,
        'ddpg': _steps,
        'td3': _steps,
        'sac': _steps,
    }
    
    # 重新对齐字符串日期与索引，确保 DRLEnsembleAgent 切片干净
    final_data = final_data.sort_values(["date", "tic"]).reset_index(drop=True)
    final_data["date"] = final_data["date"].astype(str)
    final_data.index = final_data["date"].factorize()[0]    

    # 【修复重点】：FinRL Ensemble 引擎对日期格式极其苛刻，必须强转为字符串
    final_data['date'] = final_data['date'].astype(str)
    unique_dates = final_data['date'].unique()
    
    # 动态切分数据集（前 70% 作为初始历史记忆，后 30% 用于季度滚动考核）
    split_idx = int(len(unique_dates) * 0.7)
    train_start = unique_dates[0]
    train_end = unique_dates[split_idx]
    val_test_start = unique_dates[split_idx]
    val_test_end = unique_dates[-1]
    
    stock_dim = len(final_data['tic'].unique())
    state_space = 1 + 2 * stock_dim + len(all_features) * stock_dim
    
    env_kwargs = {
        "hmax": 100, 
        "initial_amount": INITIAL_CAPITAL,
        "buy_cost_pct": 0.001,
        "sell_cost_pct": 0.001,
        "state_space": state_space, 
        "stock_dim": stock_dim,
        "tech_indicator_list": all_features, 
        "action_space": stock_dim, 
        "reward_scaling": REWARD_SCALING
    }
    
    print(f"\n>>> [5/6] 启动模型集成 (Ensemble) 引擎...")
    print(f"设定动态轮岗周期: 63天 (约3个月)")
    
    # 实例化 Ensemble 集成智能体
    ensemble_agent = DRLEnsembleAgent(
        df=final_data,
        train_period=(train_start, train_end),
        val_test_period=(val_test_start, val_test_end),
        rebalance_window=63,   
        validation_window=63,  
        print_verbosity=50,    
        **env_kwargs
    )
    
    # 五大模型的参数配置
    A2C_model_kwargs = {"n_steps": 5, "ent_coef": 0.005, "learning_rate": 0.0007}
    PPO_model_kwargs = {"ent_coef": 0.01, "n_steps": 2048, "learning_rate": 0.00025, "batch_size": 128}
    DDPG_model_kwargs = {"action_noise": "ornstein_uhlenbeck", "buffer_size": 10000, "learning_rate": 1e-4, "batch_size": 64}
    TD3_model_kwargs = {
        "action_noise": "ornstein_uhlenbeck",
        "buffer_size": 20000,
        "learning_rate": 1e-4,      # 显式设到 1e-4 ~ 3e-4 区间，避免默认步长过大
        "batch_size": 128,
    }
    SAC_model_kwargs = {}
    
    print("\n>>> [6/6] 模型点火！（大概需要几分钟）...")
    df_summary = ensemble_agent.run_ensemble_strategy(
        A2C_model_kwargs,
        PPO_model_kwargs,
        DDPG_model_kwargs,
        TD3_model_kwargs,
        SAC_model_kwargs,
        timesteps_dict
    )

    print("\n🎉 五大模型动态轮岗训练与回测完成！")
    
    # ================= 终极数据提取与画图 =================
    list_of_files = glob.glob('results/account_value_trade_ensemble_*.csv')

    if list_of_files:
        latest_file = max(list_of_files, key=os.path.getctime)
        print(f"✅ 成功截获真实交易流水: {latest_file}")
        
        df_true = pd.read_csv(latest_file)
        
        if 'account_value' in df_true.columns:
            real_initial = df_true['account_value'].iloc[0]
            real_final = df_true['account_value'].iloc[-1]
            real_return = (real_final - real_initial) / real_initial * 100
            
            print(f"\n======== 🏆 真正的终极战报 🏆 ========")
            print(f"交易周期: {df_true['date'].iloc[0]} 至 {df_true['date'].iloc[-1]}")
            print(f"初始资金: ${real_initial:,.2f}")
            print(f"期末资金: ${real_final:,.2f}")
            print(f"总收益率: {real_return:.2f}%")
            print(f"=====================================")
            
            plt.figure(figsize=(12, 6))
            if 'date' in df_true.columns:
                df_true['date'] = pd.to_datetime(df_true['date'])
                plt.plot(df_true['date'], df_true['account_value'], color='#d62728', linewidth=2)
                plt.xlabel('Date', fontsize=12)
            else:
                plt.plot(df_true.index, df_true['account_value'], color='#d62728', linewidth=2)
                plt.xlabel('Trading Days', fontsize=12)
                
            plt.title('True Ensemble Strategy Account Value (With CapEx & ROA)', fontsize=14, fontweight='bold')
            plt.ylabel('Account Value ($)', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('true_ensemble_backtest_result.png', dpi=300)
            print("\n✅ 真实集成资金曲线图已完美生成：'true_ensemble_backtest_result.png'")
        else:
            print("解析失败：在 CSV 中未找到 'account_value' 列。")
    else:
        print("未在 results 文件夹中找到任何历史流水 CSV 文件。")
    account_files = glob.glob('results/account_value_trade_ensemble_*.csv')
    if account_files:
        latest_account_file = max(account_files, key=os.path.getctime)
        shutil.copy2(latest_account_file, 'latest_account_value_trade_ensemble.csv')
        print(f"已导出最新净值表: {latest_account_file} -> latest_account_value_trade_ensemble.csv")

    action_files = glob.glob('results/actions_trade_ensemble_*.csv')
    if action_files:
        latest_action_file = max(action_files, key=os.path.getctime)
        shutil.copy2(latest_action_file, 'latest_actions_trade_ensemble.csv')
        print(f"已导出最新动作表: {latest_action_file} -> latest_actions_trade_ensemble.csv")
# ================= 启动开关 =================
if __name__ == "__main__":
    main()