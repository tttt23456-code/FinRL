# auto_fundamental_trader.py
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import shutil
from finrl.agents.stablebaselines3.models import DRLEnsembleAgent
import yfinance as yf

# 核心变化：把前两个文件导入进来！
import config
import data_pipeline
import warnings
warnings.filterwarnings("ignore")  # 屏蔽所有底层的 Future/User 警告

def main():
    
    # 1. 组装数据 (直接调用 data_pipeline 和 config)
    df_fund = data_pipeline.fetch_fundamental_data(config.TICKERS)
    df_price = data_pipeline.fetch_price_data(config.TICKERS, config.PERIOD)
    df_merged = data_pipeline.build_heterogeneous_dataset(df_price, df_fund)
    final_data = data_pipeline.feature_engineering(df_merged)
    
    all_features = config.TECH_INDICATORS + config.FUNDAMENTAL_INDICATORS
    final_data = data_pipeline.sanitize_features_df(final_data, all_features, clip_limit=1e4)

    # 重新对齐字符串日期与索引，确保 DRLEnsembleAgent 切片干净
    final_data = final_data.sort_values(["date", "tic"]).reset_index(drop=True)
    final_data["date"] = final_data["date"].astype(str)
    final_data.index = final_data["date"].factorize()[0]

    unique_dates = final_data['date'].unique()
    
    # 动态切分数据集 (前 70% 训练，后 30% 测试)
    split_idx = int(len(unique_dates) * 0.7)
    train_start = unique_dates[0]
    train_end = unique_dates[split_idx]
    val_test_start = unique_dates[split_idx]
    val_test_end = unique_dates[-1]

    stock_dim = len(final_data['tic'].unique())
    state_space = 1 + 2 * stock_dim + len(all_features) * stock_dim

    env_kwargs = {
        "hmax": 100,
        "initial_amount": config.INITIAL_CAPITAL,
        "buy_cost_pct": 0.001,
        "sell_cost_pct": 0.001,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": all_features,
        "action_space": stock_dim,
        "reward_scaling": config.REWARD_SCALING
    }

    # 2. 实例化与训练
    ensemble_agent = DRLEnsembleAgent(
        df=final_data,
        train_period=(train_start, train_end),
        val_test_period=(val_test_start, val_test_end),
        rebalance_window=63,
        validation_window=63,
        print_verbosity=99999,  # 设为一个极大的数字，完美避开底层除以 0 的 bug，同时实现“永不打印”
        **env_kwargs
    )

    df_summary = ensemble_agent.run_ensemble_strategy(
        A2C_model_kwargs=config.A2C_model_kwargs,
        PPO_model_kwargs=config.PPO_model_kwargs,
        DDPG_model_kwargs=config.DDPG_model_kwargs,
        TD3_model_kwargs=config.TD3_model_kwargs,
        SAC_model_kwargs=config.SAC_model_kwargs,
        timesteps_dict=config.timesteps_dict
    )
    print("\n🚀 五大模型动态轮岗训练与回测完成！")

    # ================= 3. 终极数据提取与画图 (修复全周期拼接) =================
    csv_files = glob.glob('results/account_value_trade_ensemble_*.csv')
    if not csv_files:
        print("⚠️ 警告：在 results 文件夹中未找到任何交易记录！")
    else:
        # 1. 读取所有的季度切片 CSV 并拼接在一起
        df_list = [pd.read_csv(f) for f in csv_files]
        df_true = pd.concat(df_list)
        
        # 2. 按日期排序并去重（抹平不同阶段交界处的重叠数据）
        df_true = df_true.sort_values('date').drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
        
        # 3. 计算全周期收益
        real_initial = df_true['account_value'].iloc[0]
        real_final = df_true['account_value'].iloc[-1]
        real_return = (real_final - real_initial) / real_initial * 100
        
        print(f"\n======== 🏆 真正的终极战报 (全周期) 🏆 ========")
        print(f"交易周期: {df_true['date'].iloc[0]} 至 {df_true['date'].iloc[-1]}")
        print(f"初始资金: ${real_initial:,.2f}")
        print(f"期末资金: ${real_final:,.2f}")
        print(f"总收益率: {real_return:.2f}%")
        print(f"===============================================")
        
        # 4. 画图
        plt.figure(figsize=(12, 6))
        df_true['date'] = pd.to_datetime(df_true['date'])
        plt.plot(df_true['date'], df_true['account_value'], color='#d62728', linewidth=2)
        plt.xlabel('Date', fontsize=12)
        plt.title('True Ensemble Strategy Account Value (Full Period)', fontsize=14, fontweight='bold')
        plt.ylabel('Account Value ($)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('latest_true_ensemble_backtest_result.png', dpi=300)
        print("\n✅ 全周期真实资金曲线图已完美生成: 'latest_true_ensemble_backtest_result.png'")
        
        # 5. 保存一张汇总表
        df_true.to_csv('latest_account_value_trade_ensemble.csv', index=False)
        print("✅ 完整交易流水已自动合并且保存至: 'latest_account_value_trade_ensemble.csv'")

if __name__ == "__main__":
    main()