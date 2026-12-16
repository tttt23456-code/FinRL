import argparse
import json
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
STATE_PATH = "portfolio_state.json"


# ================= 1. 本地持仓账本管理 =================
def load_portfolio() -> dict:
    """读取本地持仓账本；首次运行自动按 30 万初始资金创建"""
    if not os.path.exists(STATE_PATH):
        state = {
            "cash": float(getattr(config, "REAL_CAPITAL", 300_000.0)),
            "positions": {tic: {"shares": 0, "avg_cost": 0.0} for tic in sorted(config.TICKERS)},
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_portfolio(state)
        return state

    with open(STATE_PATH, "r", encoding="utf-8") as f:
        state = json.load(f)

    # 确保配置里的所有标的都在账本中
    for tic in sorted(config.TICKERS):
        state["positions"].setdefault(tic, {"shares": 0, "avg_cost": 0.0})
    return state


def save_portfolio(state: dict):
    state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def record_trade():
    """交互式记录你的真实买卖操作，更新 portfolio_state.json"""
    state = load_portfolio()
    sorted_tics = sorted(config.TICKERS)

    print("\n" + "=" * 60)
    print(f"📝 记录真实成交 | 当前可用现金: {state['cash']:,.2f} 元")
    print("=" * 60)
    for idx, tic in enumerate(sorted_tics, 1):
        name = config.TICKER_NAMES.get(tic, tic)
        pos = state["positions"][tic]
        print(f"  [{idx}] {name:<10} ({tic}) | 当前持仓: {pos['shares']} 股 (成本: {pos['avg_cost']:.2f})")
    print("  [0] 退出保存")
    print("-" * 60)

    while True:
        choice = input("请选择要记录的标的编号 (0-5): ").strip()
        if choice == "0" or choice == "":
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(sorted_tics)):
            print("⚠️ 编号无效，请重新输入。")
            continue

        tic = sorted_tics[int(choice) - 1]
        name = config.TICKER_NAMES.get(tic, tic)
        side = input(f"操作方向 ({name}) [b=买入 / s=卖出]: ").strip().lower()
        if side not in ("b", "s"):
            print("⚠️ 请输入 b 或 s。")
            continue

        try:
            shares = int(input("成交股数 (如 100): ").strip())
            price = float(input("成交均价 (元): ").strip())
            if shares <= 0 or price <= 0:
                raise ValueError
        except ValueError:
            print("⚠️ 股数和价格必须为正数。")
            continue

        pos = state["positions"][tic]
        if side == "b":
            cost = shares * price
            if cost > state["cash"]:
                confirm = input(f"⚠️ 成交额 {cost:,.2f} 超过账面现金 {state['cash']:,.2f}，是否仍要记录(y/n)? ").strip().lower()
                if confirm != "y":
                    continue
            total_shares = pos["shares"] + shares
            pos["avg_cost"] = (pos["shares"] * pos["avg_cost"] + cost) / total_shares
            pos["shares"] = total_shares
            state["cash"] -= cost
            print(f"✅ 已记录买入: {name} +{shares} 股 @ {price:.2f}，剩余现金: {state['cash']:,.2f} 元")
        else:
            if shares > pos["shares"]:
                print(f"⚠️ 卖出股数 ({shares}) 大于当前持仓 ({pos['shares']})，已取消。")
                continue
            pos["shares"] -= shares
            if pos["shares"] == 0:
                pos["avg_cost"] = 0.0
            state["cash"] += shares * price
            print(f"✅ 已记录卖出: {name} -{shares} 股 @ {price:.2f}，剩余现金: {state['cash']:,.2f} 元")

        save_portfolio(state)

    print(f"\n💾 账本已保存至 {STATE_PATH}")

def show_status():
    """快速查看此时此刻的持仓总数、最新市值、盈亏与现金汇总"""
    state = load_portfolio()
    sorted_tics = sorted(config.TICKERS)
    current_cash = float(state["cash"])

    today = datetime.now()
    start_str = (today - timedelta(days=15)).strftime("%Y-%m-%d")
    end_str = today.strftime("%Y-%m-%d")

    print(">>> 正在拉取最新价格计算实时持仓...")
    total_shares = 0
    total_cost_val = 0.0
    total_mkt_val = 0.0
    rows = []

    for tic in sorted_tics:
        name = config.TICKER_NAMES.get(tic, tic)
        pos = state["positions"][tic]
        sh = int(pos["shares"])
        avg_cost = float(pos["avg_cost"])
        total_shares += sh

        try:
            df_one = fetch_single_asset(tic, start_str, end_str)
            latest_price = float(df_one.iloc[-1]["close"])
        except Exception:
            latest_price = avg_cost  # 断网或拉取失败时用成本价兜底

        cost_val = sh * avg_cost
        mkt_val = sh * latest_price
        pnl = mkt_val - cost_val
        pnl_pct = (pnl / cost_val * 100) if cost_val > 0 else 0.0

        total_cost_val += cost_val
        total_mkt_val += mkt_val
        rows.append((name, tic, sh, avg_cost, latest_price, mkt_val, pnl, pnl_pct))

    total_equity = current_cash + total_mkt_val
    total_pnl = total_mkt_val - total_cost_val
    total_pnl_pct = (total_pnl / total_cost_val * 100) if total_cost_val > 0 else 0.0

    print("\n" + "=" * 96)
    print(f"💼 当前实时持仓快照 | 账本最后更新: {state.get('last_updated', '-')}")
    print("=" * 96)
    print(f"{'标的名称':<10} {'代码':<11} {'持仓股数':>8} {'成本价':>9} {'最新价':>9} {'当前市值(元)':>12} {'浮动盈亏(元)':>14}")
    print("-" * 96)
    for name, tic, sh, avg_cost, price, mkt_val, pnl, pnl_pct in rows:
        pnl_str = f"{pnl:+,.0f} ({pnl_pct:+.1f}%)" if sh > 0 else "-"
        print(f"{name:<10} {tic:<11} {sh:>7}股 {avg_cost:>9.2f} {price:>9.2f} {mkt_val:>12,.0f} {pnl_str:>14}")
    print("-" * 96)
    print(
        f"📊 汇总 | 持仓总股数: {total_shares:,} 股 | 持仓总市值: {total_mkt_val:,.0f} 元 "
        f"| 可用现金: {current_cash:,.0f} 元 | 总资产: {total_equity:,.0f} 元"
    )
    print(f"📈 持仓总盈亏: {total_pnl:+,.0f} 元 ({total_pnl_pct:+.2f}%)")
    print("=" * 96)

# ================= 2. 行情拉取与环境构建 =================
def fetch_single_asset(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """自动区分 A 股个股(腾讯源)与 ETF(新浪源)，绕开东方财富限流"""
    code, market = ticker.split(".")
    prefixed_symbol = f"{market.lower()}{code}"
    start_str = start_date.replace("-", "")
    end_str = end_date.replace("-", "")

    if ticker in config.ETF_TICKERS:
        df = ak.fund_etf_hist_sina(symbol=prefixed_symbol)
    else:
        df = ak.stock_zh_a_hist_tx(
            symbol=prefixed_symbol, start_date=start_str, end_date=end_str, adjust="qfq"
        )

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
    print(f">>> 正在拉取 {len(config.TICKERS)} 个标的行情 ({start_date} ~ {end_date})...")
    frames = []
    for tic in config.TICKERS:
        name = config.TICKER_NAMES.get(tic, tic)
        print(f"    拉取 {name} ({tic})...")
        frames.append(fetch_single_asset(tic, start_date, end_date))

    raw_df = pd.concat(frames, ignore_index=True)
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


def build_env(df: pd.DataFrame, initial_amount=None, num_stock_shares=None) -> StockTradingEnv:
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    df.index = df["date"].factorize()[0]

    stock_dim = len(config.TICKERS)
    state_space = 1 + 2 * stock_dim + len(config.TECH_INDICATORS) * stock_dim

    env_kwargs = {
        "hmax": 100,
        "initial_amount": config.INITIAL_CAPITAL if initial_amount is None else initial_amount,
        "num_stock_shares": [0] * stock_dim if num_stock_shares is None else num_stock_shares,
        "buy_cost_pct": [0.001] * stock_dim,
        "sell_cost_pct": [0.001] * stock_dim,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": config.TECH_INDICATORS,
        "action_space": stock_dim,
        "reward_scaling": config.REWARD_SCALING,
    }
    return StockTradingEnv(df=df, **env_kwargs)


# ================= 3. 训练与每日差额调仓建议 =================
def train_model():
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
    """基于本地真实持仓账本，计算并只高亮今日需要调整的操作"""
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ 未找到已训练模型 ({MODEL_PATH})，请先运行: python daily_signal.py --train")
        return

    state = load_portfolio()
    sorted_tics = sorted(config.TICKERS)
    current_shares_list = [state["positions"][tic]["shares"] for tic in sorted_tics]
    current_cash = float(state["cash"])

    today = datetime.now()
    start_str = (today - timedelta(days=180)).strftime("%Y-%m-%d")
    end_str = today.strftime("%Y-%m-%d")

    df = prepare_data(start_str, end_str)
    latest_date = df["date"].max()
    df_latest = df[df["date"] == latest_date].copy()

    # 计算当前真实总资产 = 现金 + 持仓市值
    prices = {
        tic: float(df_latest.loc[df_latest["tic"] == tic, "close"].values[0])
        for tic in sorted_tics
    }
    holdings_value = sum(state["positions"][tic]["shares"] * prices[tic] for tic in sorted_tics)
    total_equity = current_cash + holdings_value

    # 将真实持仓与现金注入环境，生成符合你当前状态的推理结果
    env_pred = build_env(df_latest, initial_amount=current_cash, num_stock_shares=current_shares_list)
    obs = env_pred.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    model = PPO.load(MODEL_PATH)
    actions, _ = model.predict(obs, deterministic=True)

    threshold = config.SIGNAL_THRESHOLD
    raw_scores = [max(float(act), 0.0) if act > threshold else 0.0 for act in actions]
    score_sum = sum(raw_scores)
    weights = [s / max(score_sum, 1.5) for s in raw_scores] if score_sum > 0 else [0.0] * len(sorted_tics)

    print("\n" + "=" * 96)
    print(f"📅 每日调仓评估 | 行情日期: {latest_date} | 当前总资产: {total_equity:,.0f} 元 (现金: {current_cash:,.0f} | 持仓: {holdings_value:,.0f})")
    print("=" * 96)
    print(f"{'标的名称':<10} {'最新价':>8} {'信号':>7} {'现有持仓':>10} {'目标持仓':>10}   {'今日操作建议 (仅看变动)'}")
    print("-" * 96)

    modifications = []

    for tic, act, w in zip(sorted_tics, actions, weights):
        name = config.TICKER_NAMES.get(tic, tic)
        price = prices[tic]
        curr_sh = state["positions"][tic]["shares"]

        if act > threshold:
            target_amt = total_equity * w
            target_sh = int(target_amt // (price * 100)) * 100
        elif act < -threshold:
            target_sh = 0
        else:
            # 信号在观望区间：保持现有持仓不动
            target_sh = curr_sh

        delta = target_sh - curr_sh
        if delta > 0:
            est_cost = delta * price
            op_str = f"🟢 买入 +{delta} 股 (约 {est_cost:,.0f} 元)"
            modifications.append(f"• 买入 {name} ({tic}): +{delta} 股，参考价 {price:.2f}，预计需 {est_cost:,.0f} 元")
        elif delta < 0:
            est_get = abs(delta) * price
            op_str = f"🔴 卖出 {delta} 股 (约回笼 {est_get:,.0f} 元)"
            modifications.append(f"• 卖出 {name} ({tic}): {delta} 股，参考价 {price:.2f}，预计回笼 {est_get:,.0f} 元")
        else:
            op_str = "⚪ 不动"

        print(f"{name:<10} {price:>8.2f} {act:>+7.3f} {curr_sh:>8}股 {target_sh:>8}股   {op_str}")

    print("=" * 96)
    print("📌 今日只需执行的改动清单：")
    if not modifications:
        print("   ✅ 当前持仓与模型目标一致，今天无需任何操作。")
    else:
        for item in modifications:
            print(f"   {item}")
        print("\n💡 若你实际执行了交易，请运行 `python daily_signal.py --record` 更新本地持仓账本。")
    print("=" * 96)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5 标的每日强化学习调仓助手")
    parser.add_argument("--train", action="store_true", help="重新训练并保存模型")
    parser.add_argument("--record", action="store_true", help="记录实际买入/卖出成交，更新持仓账本")
    parser.add_argument("--status", action="store_true", help="查看当前实时持仓总数、市值与盈亏")
    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.record:
        record_trade()
    elif args.status:
        show_status()
    else:
        predict_today()