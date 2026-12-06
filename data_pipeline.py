import pandas as pd
import numpy as np
import time
import yfinance as yf
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
import akshare as ak
import config

def fetch_price_data(tickers, period):
    if config.MARKET == "US":
        # 原有的 yfinance 逻辑
        pass
    elif config.MARKET == "CN":
        # 使用 AKShare 拉取 A 股历史行情（需处理前复权）
        # 将拉取的数据列名统一重命名为 date, tic, open, high, low, close, volume，以便后续特征工程复用
        pass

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
        except Exception as e:
             print(f"获取 {tic} 财务数据时出错: {e}")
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
    
    # ===== 新增这一行：强制统一时间格式为字符串，消除 VIX 合并时的类型冲突 =====
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=config.TECH_INDICATORS,
        use_vix=True,       # 开启恐慌系数
        use_turbulence=True # <--- 开启强制动荡指数计算
    )
    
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