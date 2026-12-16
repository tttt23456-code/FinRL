import argparse
import json
import os
from datetime import datetime, timedelta

import akshare as ak
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import config
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.meta.preprocessor.preprocessors import FeatureEngineer

MODEL_PATH = os.path.join("trained_models", "daily_ppo_5assets.zip")
VECNORM_PATH = os.path.join("trained_models", "daily_ppo_5assets_vecnorm.pkl")
STATE_PATH = "portfolio_state.json"


# ================= 1. 本地持仓账本管理 =================
def load_portfolio() -> dict:
    """读取本地持仓账本；首次运行自动按 REAL_CAPITAL 创建"""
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
            latest_price = avg_cost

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
    """构造 FinRL 交易环境，默认统一使用 config.REAL_CAPITAL 对齐实盘资金量级"""
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    df.index = df["date"].factorize()[0]

    stock_dim = len(config.TICKERS)
    state_space = 1 + 2 * stock_dim + len(config.TECH_INDICATORS) * stock_dim
    default_cap = float(getattr(config, "REAL_CAPITAL", config.INITIAL_CAPITAL))

    env_kwargs = {
        "hmax": 100,
        "initial_amount": default_cap if initial_amount is None else initial_amount,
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


# ================= 3. 训练、每日推理与样本外回测 =================
def train_model():
    today_str = datetime.now().strftime("%Y-%m-%d")
    df = prepare_data(config.START_DATE, today_str)

    # 使用 VecNormalize 对观测特征与奖励做标准化
    raw_vec = DummyVecEnv([lambda: build_env(df)])
    env = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

    print(f">>> 开始训练带 VecNormalize 归一化的 PPO 模型 (总步数: {config._steps})...")
    model = PPO("MlpPolicy", env, verbose=1, **config.PPO_model_kwargs)
    model.learn(total_timesteps=config._steps)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    env.save(VECNORM_PATH)
    print(f"\n✅ 模型已保存至: {MODEL_PATH}")
    print(f"✅ 归一化统计参数已保存至: {VECNORM_PATH}")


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

    prices = {
        tic: float(df_latest.loc[df_latest["tic"] == tic, "close"].values[0])
        for tic in sorted_tics
    }
    holdings_value = sum(state["positions"][tic]["shares"] * prices[tic] for tic in sorted_tics)
    total_equity = current_cash + holdings_value

    raw_vec = DummyVecEnv([lambda: build_env(df_latest, initial_amount=current_cash, num_stock_shares=current_shares_list)])
    if os.path.exists(VECNORM_PATH):
        env_pred = VecNormalize.load(VECNORM_PATH, raw_vec)
        env_pred.training = False
        env_pred.norm_reward = False
    else:
        print("⚠️ 未检测到 VecNormalize 参数文件，当前按旧版未归一化模型推理；建议运行一次 `python daily_signal.py --train` 更新模型。")
        env_pred = raw_vec

    obs = env_pred.reset()
    model = PPO.load(MODEL_PATH)
    actions, _ = model.predict(obs, deterministic=True)
    actions = np.asarray(actions).reshape(-1)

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


def run_backtest(test_days: int = 90):
    """严格样本外回测：用切分点之前的数据训练(含 VecNormalize)，在最近 N 天按实盘规则逐日模拟"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    today = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    cutoff_str = (today - timedelta(days=test_days)).strftime("%Y-%m-%d")
    init_cap = float(getattr(config, "REAL_CAPITAL", 300_000.0))

    print(f">>> 准备样本外回测 | 训练集: {config.START_DATE} ~ {cutoff_str} | 测试集: {cutoff_str} ~ {today_str} | 初始资金: {init_cap:,.0f} 元")
    full_df = prepare_data(config.START_DATE, today_str)

    train_df = full_df[full_df["date"] < cutoff_str].copy()
    test_df = full_df[full_df["date"] >= cutoff_str].copy()

    test_dates = sorted(test_df["date"].unique())
    if len(train_df) == 0 or len(test_dates) < 5:
        print("⚠️ 切分后的训练或测试数据不足，请检查 START_DATE 或 --days 参数。")
        return

    # 1. 仅用样本内数据训练带 VecNormalize 的临时模型（不覆盖实盘模型文件）
    print(f">>> 正在训练集上拟合回测专用 PPO+VecNormalize 模型 (总步数: {config._steps})...")
    train_vec = DummyVecEnv([lambda: build_env(train_df, initial_amount=init_cap)])
    env_train = VecNormalize(train_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env_train, verbose=0, **config.PPO_model_kwargs)
    model.learn(total_timesteps=config._steps)
    env_train.training = False
    env_train.norm_reward = False
    print(">>> 训练完成，开始按实盘规则逐日回测...")

    # 2. 初始化回测账户与等权基准
    sorted_tics = sorted(config.TICKERS)
    threshold = config.SIGNAL_THRESHOLD
    fee_rate = 0.001

    cash = init_cap
    shares = {tic: 0 for tic in sorted_tics}
    trade_count = 0
    total_fees = 0.0
    total_turnover = 0.0

    day0_df = test_df[test_df["date"] == test_dates[0]]
    bh_shares = {
        tic: (init_cap / len(sorted_tics)) / float(day0_df.loc[day0_df["tic"] == tic, "close"].values[0])
        for tic in sorted_tics
    }

    rl_curve = []
    bh_curve = []
    action_history = []

    # 3. 逐日模拟推理与调仓
    for d in test_dates:
        df_day = test_df[test_df["date"] == d].copy()
        prices = {
            tic: float(df_day.loc[df_day["tic"] == tic, "close"].values[0])
            for tic in sorted_tics
        }

        curr_shares_list = [shares[tic] for tic in sorted_tics]
        holdings_val = sum(shares[tic] * prices[tic] for tic in sorted_tics)
        total_equity = cash + holdings_val

        env_day = build_env(df_day, initial_amount=cash, num_stock_shares=curr_shares_list)
        obs = env_day.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        # 使用训练期学到的归一化参数对当日状态做标准化
        norm_obs = env_train.normalize_obs(np.asarray(obs, dtype=np.float32))
        actions, _ = model.predict(norm_obs, deterministic=True)
        actions = np.asarray(actions).reshape(-1)
        action_history.append(actions)

        raw_scores = [max(float(act), 0.0) if act > threshold else 0.0 for act in actions]
        score_sum = sum(raw_scores)
        weights = [s / max(score_sum, 1.5) for s in raw_scores] if score_sum > 0 else [0.0] * len(sorted_tics)

        deltas = {}
        for tic, act, w in zip(sorted_tics, actions, weights):
            if act > threshold:
                target_sh = int((total_equity * w) // (prices[tic] * 100)) * 100
            elif act < -threshold:
                target_sh = 0
            else:
                target_sh = shares[tic]
            deltas[tic] = target_sh - shares[tic]

        # 先卖后买
        for tic, delta in deltas.items():
            if delta < 0:
                sell_sh = abs(delta)
                amount = sell_sh * prices[tic]
                fee = amount * fee_rate
                cash += amount - fee
                shares[tic] -= sell_sh
                trade_count += 1
                total_fees += fee
                total_turnover += amount

        for tic, delta in deltas.items():
            if delta > 0:
                max_affordable = int(cash // (prices[tic] * (1 + fee_rate) * 100)) * 100
                buy_sh = min(delta, max_affordable)
                if buy_sh > 0:
                    amount = buy_sh * prices[tic]
                    fee = amount * fee_rate
                    cash -= amount + fee
                    shares[tic] += buy_sh
                    trade_count += 1
                    total_fees += fee
                    total_turnover += amount

        end_equity = cash + sum(shares[tic] * prices[tic] for tic in sorted_tics)
        bh_equity = sum(bh_shares[tic] * prices[tic] for tic in sorted_tics)
        rl_curve.append(end_equity)
        bh_curve.append(bh_equity)

    # 4. 计算核心绩效指标
    def calc_metrics(curve):
        arr = np.array(curve, dtype=float)
        tot_ret = (arr[-1] / arr[0] - 1.0) * 100
        ann_ret = ((arr[-1] / arr[0]) ** (252 / max(len(arr) - 1, 1)) - 1.0) * 100
        max_dd = ((arr / np.maximum.accumulate(arr)) - 1.0).min() * 100
        rets = np.diff(arr) / arr[:-1]
        sharpe = (np.mean(rets) / np.std(rets) * np.sqrt(252)) if len(rets) > 1 and np.std(rets) > 1e-9 else 0.0
        return arr[-1], tot_ret, ann_ret, max_dd, sharpe

    rl_end, rl_ret, rl_ann, rl_dd, rl_sharpe = calc_metrics(rl_curve)
    bh_end, bh_ret, bh_ann, bh_dd, bh_sharpe = calc_metrics(bh_curve)

    print("\n" + "=" * 86)
    print(f"📊 样本外回测报告 | 区间: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)} 个交易日) | 初始资金: {init_cap:,.0f} 元")
    print("=" * 86)
    print(f"{'评估指标':<18} {'RL 实盘规则策略':>24} {'5标的等权买入持有(基准)':>26}")
    print("-" * 86)
    print(f"{'期末总资产 (元)':<18} {rl_end:>24,.0f} {bh_end:>26,.0f}")
    print(f"{'区间累计收益率':<18} {rl_ret:>+23.2f}% {bh_ret:>+25.2f}%")
    print(f"{'年化收益率':<18} {rl_ann:>+23.2f}% {bh_ann:>+25.2f}%")
    print(f"{'最大回撤':<18} {rl_dd:>23.2f}% {bh_dd:>25.2f}%")
    print(f"{'夏普比率 (Sharpe)':<18} {rl_sharpe:>24.2f} {bh_sharpe:>26.2f}")
    print("-" * 86)
    print(f"🔄 交易统计 | 累计调仓次数: {trade_count} 次 | 累计换手金额: {total_turnover:,.0f} 元 | 预估手续费: {total_fees:,.0f} 元")

    # 5. 信号分布诊断
    act_mat = np.array(action_history)
    print("-" * 86)
    print(f"🔍 模型信号分布诊断 (当前阈值 ±{threshold}):")
    print(f"{'标的名称':<10} {'最小值':>8} {'均值':>8} {'最大值':>8} {'触发买(天)':>12} {'触发卖(天)':>12}")
    for idx, tic in enumerate(sorted_tics):
        col = act_mat[:, idx]
        name = config.TICKER_NAMES.get(tic, tic)
        buy_days = int(np.sum(col > threshold))
        sell_days = int(np.sum(col < -threshold))
        print(f"{name:<10} {col.min():>+8.3f} {col.mean():>+8.3f} {col.max():>+8.3f} {buy_days:>10}天 {sell_days:>10}天")
    print("=" * 86)

    # 6. 保存净值对比图
    chart_path = "backtest_3m_result.png"
    plt.figure(figsize=(10, 5))
    plt.plot(test_dates, rl_curve, label=f"RL Strategy ({rl_ret:+.2f}%)", linewidth=2)
    plt.plot(test_dates, bh_curve, label=f"Equal-Weight Buy & Hold ({bh_ret:+.2f}%)", linestyle="--", linewidth=1.8)
    plt.title(f"Out-of-Sample Backtest ({test_dates[0]} to {test_dates[-1]})")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (CNY)")
    step = max(len(test_dates) // 8, 1)
    plt.xticks(test_dates[::step], rotation=30)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"📈 净值对比曲线已保存至: {chart_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5 标的每日强化学习调仓助手")
    parser.add_argument("--train", action="store_true", help="重新训练并保存实盘模型")
    parser.add_argument("--record", action="store_true", help="记录实际买入/卖出成交，更新持仓账本")
    parser.add_argument("--status", action="store_true", help="查看当前实时持仓总数、市值与盈亏")
    parser.add_argument("--backtest", action="store_true", help="运行严格样本外回测（默认测近 90 天）")
    parser.add_argument("--days", type=int, default=90, help="回测天数，配合 --backtest 使用（默认 90 天）")
    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.record:
        record_trade()
    elif args.status:
        show_status()
    elif args.backtest:
        run_backtest(test_days=args.days)
    else:
        predict_today()