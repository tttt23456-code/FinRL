import yfinance as yf
import pandas as pd

# 1. 设定你要拉取的标的，比如拉取苹果公司（AAPL）或标普500指数ETF（SPY）
ticker = "AAPL"

# 2. 下载一段历史日线数据
df = yf.download(ticker, start="2025-01-01", end="2026-01-01")

# 1. 计算每日收益率（今天的收盘价相比昨天的变化百分比）
df['Return'] = df['Close'].pct_change()

# 2. 计算 5 日简单移动平均线（SMA）
df['SMA_5'] = df['Close'].rolling(window=5).mean()

# 3. 清理掉因为计算均线而产生的空数据（NaN）
df = df.dropna()


# 再次打印看看变成了什么样
print(df.head())

# ==========================================
# 4. 构建一个极简的“交易策略与回测循环”
# ==========================================
print("\n--- 开始模拟交易 ---")

# 遍历我们刚才算好的每一天的数据（这就是在模拟时间的流逝）
for index, row in df.iterrows():
    current_price = row['Close'].iloc[0] if isinstance(row['Close'], pd.Series) else row['Close']
    daily_return = row['Return'].iloc[0] if isinstance(row['Return'], pd.Series) else row['Return']
    
    # 策略逻辑（Action）：如果今天涨幅超过 1%，我们就追涨买入；跌幅超过 1% 就止损卖出
    if daily_return > 0.01:
        action = "🟢 买入 (Buy)"
    elif daily_return < -0.01:
        action = "🔴 卖出 (Sell)"
    else:
        action = "⚪ 观望 (Hold)"
        
    # 打印每一天的“状态”和做出的“动作”
    print(f"日期: {index.date()} | 收盘价: {current_price:.2f} | 收益率: {daily_return*100:5.2f}% | 动作: {action}")