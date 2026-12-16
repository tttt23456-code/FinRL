import argparse
import os
from datetime import datetime, timedelta

import akshare as ak
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

import config
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.meta.preprocessor.preprocessors import FeatureEngineer

MODEL_PATH = os.path.join("trained_models", "daily_ppo_5assets.zip")


def fetch_single_asset(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """自动区分 A 股个股(腾讯源)与 ETF(新浪源)，彻底绕开东方财富限流"""
    code, market = ticker.split(".")
    prefixed_symbol = f"{market.lower()}{code}"  # 如 600519.SH -> sh600519
    start_str = start_date.replace("-", "")
    end_str = end_date.replace("-", "")

    if ticker in config.ETF_TICKERS:
        df = ak.fund_etf_hist_sina(symbol=prefixed_symbol)
    else:
        df = ak.stock_zh_a_hist_tx(
            symbol=prefixed_symbol, start_date=start_str, end_date=end_str, adjust="qfq"
        )

    # 兼容个别版本腾讯接口返回 amount 而非 volume 的情况
    if "volume" not in df.columns and "amount" in df.columns:
        df["volume"] = df["amount"]

    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tic"] = ticker
    return df


def prepare_data(start_date: str, end_date: str) -> pd.DataFrame:
    """拉取 5 个标的数据、对齐交易日并计算技术指标"""
    print(f">>> 正在拉取 {len(config.TICKERS)} 个标的行情 ({start_date} ~ {end_date})...")
    frames = []
    for tic in config.TICKERS:
        name = config.TICKER_NAMES.get(tic, tic)
        print(f"    拉取 {name} ({tic})...")
        frames.append(fetch_single_asset(tic, start_date, end_date))

    raw_df = pd.concat(frames, ignore_index=True)

    # 只保留 5 个标的共同存在的交易日，防止某只停牌导致状态维度错位
    date_counts = raw_df.groupby("date")["tic"].nunique()
    valid_dates = date_counts[date_counts == len(config.TICKERS)].index
    raw_df = raw_df[raw_df["date"].isin(valid_dates)].copy()
    raw_df = raw_df.sort_values(["date", "tic"]).reset_index(drop=True)

    print(">>> 正在计算技术指标...")
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=config.TECH_INDICATORS,
        use_vix=False,
        use_turbulence=False,
        user_defined_feature=False,
    )
    processed = fe.preprocess_data(raw_df)
    processed = processed.fillna(0).replace([np.inf, -np.inf], 0)
    processed = processed.sort_values(["date", "tic"]).reset_index(drop=True)
    return processed


def build_env(df: pd.DataFrame) -> StockTradingEnv:
    """构造与训练/推理完全一致的 FinRL 交易环境"""
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    # FinRL 要求按天编号作为 index
    df.index = df["date"].factorize()[0]

    stock_dim = len(config.TICKERS)
    state_space = 1 + 2 * stock_dim + len(config.TECH_INDICATORS) * stock_dim

    env_kwargs = {
        "hmax": 100,
        "initial_amount": config.INITIAL_CAPITAL,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [0.001] * stock_dim,
        "sell_cost_pct": [0.001] * stock_dim,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": config.TECH_INDICATORS,
        "action_space": stock_dim,
        "reward_scaling": config.REWARD_SCALING,
    }
    return StockTradingEnv(df=df, **env_kwargs)


def train_model():
    """低频训练：每月或每季度运行一次即可"""
    today_str = datetime.now().strftime("%Y-%m-%d")
    df = prepare_data(config.START_DATE, today_str)
    env = build_env(df)

    print(f">>> 开始训练 PPO 强化学习模型 (总步数: {config._steps})...")
    model = PPO("MlpPolicy", env, verbose=1, **config.PPO_model_kwargs)
    model.learn(total_timesteps=config._steps)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\n✅ 模型训练完成并保存至: {MODEL_PATH}")


def predict_today():
    """每日信号：每天收盘前(如 14:40)或盘后运行，输出买卖建议与 30 万资金配比"""
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ 未找到已训练模型 ({MODEL_PATH})，请先运行: python daily_signal.py --train")
        return

    today = datetime.now()
    start_str = (today - timedelta(days=180)).strftime("%Y-%m-%d")
    end_str = today.strftime("%Y-%m-%d")

    df = prepare_data(start_str, end_str)
    latest_date = df["date"].max()
    df_latest = df[df["date"] == latest_date].copy()

    env_pred = build_env(df_latest)
    obs = env_pred.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    model = PPO.load(MODEL_PATH)
    actions, _ = model.predict(obs, deterministic=True)

    sorted_tics = sorted(config.TICKERS)
    threshold = config.SIGNAL_THRESHOLD
    total_capital = getattr(config, "REAL_CAPITAL", 300_000.0)

    # 1. 根据买入信号强度计算目标权重（信号越强配得越多；弱信号时自动保留现金，不强行满仓）
    raw_scores = [max(float(act), 0.0) if act > threshold else 0.0 for act in actions]
    score_sum = sum(raw_scores)
    # 分母取 max(score_sum, 1.5)：若只有1只弱买入信号，不会盲目打满100%仓位
    weights = [s / max(score_sum, 1.5) for s in raw_scores] if score_sum > 0 else [0.0] * len(sorted_tics)

    print("\n" + "=" * 92)
    print(f"📅 每日强化学习交易信号 | 最新数据日期: {latest_date} | 总资金: {total_capital:,.0f} 元 | 阈值: ±{threshold}")
    print("=" * 92)
    print(f"{'标的名称':<10} {'代码':<11} {'最新价':>8} {'信号':>7} {'今日建议':<12} {'建议仓位':>8} {'建议金额(元)':>12} {'约合股数(100股整)'}")
    print("-" * 92)

    total_allocated = 0.0
    for tic, act, w in zip(sorted_tics, actions, weights):
        name = config.TICKER_NAMES.get(tic, tic)
        close_price = float(df_latest.loc[df_latest["tic"] == tic, "close"].values[0])

        if act > threshold:
            advice = "🟢 买入/加仓"
            target_amt = total_capital * w
            # 按 A 股 1 手 (100股) 向下取整
            shares = int(target_amt // (close_price * 100)) * 100
            actual_amt = shares * close_price
            total_allocated += actual_amt
            share_str = f"{shares} 股" if shares > 0 else "不足1手(观望)"
            amt_str = f"{target_amt:,.0f}"
            w_str = f"{w * 100:.1f}%"
        elif act < -threshold:
            advice = "🔴 卖出/减仓"
            w_str, amt_str, share_str = "0.0%", "0", "清仓/减持"
        else:
            advice = "⚪ 持有/观望"
            w_str, amt_str, share_str = "-", "-", "保持现状"

        print(f"{name:<10} {tic:<11} {close_price:>8.2f} {act:>+7.3f} {advice:<12} {w_str:>8} {amt_str:>12}   {share_str}")

    cash_left = total_capital - total_allocated
    print("-" * 92)
    print(f"💰 资金汇总 | 预计实买总金额: {total_allocated:,.0f} 元 ({total_allocated / total_capital * 100:.1f}%) | 建议保留现金: {cash_left:,.0f} 元 ({cash_left / total_capital * 100:.1f}%)")
    print("=" * 92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5 标的每日强化学习交易信号助手")
    parser.add_argument("--train", action="store_true", help="重新训练并保存模型")
    args = parser.parse_args()

    if args.train:
        train_model()
    else:
        predict_today()