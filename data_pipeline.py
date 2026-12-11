import pandas as pd
import numpy as np
import time
import yfinance as yf
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
import akshare as ak
import config
import random
import os

def fetch_price_data(tickers, period="5y"):
    
    # 【核心防御】：定义缓存文件名，并检查文件是否存在
    cache_file = f"cache_price_{config.MARKET}.csv"
    if os.path.exists(cache_file):
        print(f">>> [2/6] 🟢 命中本地缓存！直接读取 {cache_file}，零网络请求，彻底免疫封禁...")
        return pd.read_csv(cache_file)
        
    # ==================== 美股通道 ====================
    if config.MARKET == "US":
        print(">>> [2/6] 正在通过 yfinance 极速拉取美股高频量价数据...")
        df_price = yf.download(tickers, period=period)
        if df_price.empty:
            raise ValueError("未能获取任何美股量价数据，请检查网络！")
        
        df_price = df_price.stack(level=1).rename_axis(['date', 'tic']).reset_index()
        df_price.columns = [c.lower() for c in df_price.columns]
        df_price['date'] = pd.to_datetime(df_price['date']).dt.strftime('%Y-%m-%d')
        
        # 【落盘保存】
        df_price.to_csv(cache_file, index=False)
        return df_price

    # ==================== A 股通道 ====================
    elif config.MARKET == "CN":
        print(">>> [2/6] 正在通过 AKShare 极速拉取 A 股高频量价数据...")
        
        start_d = getattr(config, 'START_DATE', '2021-01-01').replace('-', '')
        end_d = getattr(config, 'END_DATE', '2026-12-31').replace('-', '')
        
        df_list = []
        for tic in tickers:
            symbol = tic.split('.')[0] if '.' in tic else tic
            try:
                df = ak.stock_zh_a_hist_em(symbol=symbol, period="daily", start_date=start_d, end_date=end_d, adjust="qfq")
                if df is None or df.empty:
                    print(f"⚠️ 警告: {tic} 数据为空，跳过该标的")
                    continue
                    
                df = df[['日期', '开盘', '最高', '最低', '收盘', '成交量']]
                df.columns = ['date', 'open', 'high', 'low', 'close', 'volume']
                df['tic'] = tic
                
                df_list.append(df)
            except Exception as e:
                print(f"获取 {tic} A 股行情出错: {e}")
                
            time.sleep(random.uniform(2.5, 4.0))
            
        if not df_list:
            raise ValueError("未能获取任何 A 股量价数据，请检查网络或 AKShare 接口！")
            
        df_price = pd.concat(df_list).reset_index(drop=True)
        df_price['date'] = pd.to_datetime(df_price['date']).dt.strftime('%Y-%m-%d')
        
        # 【落盘保存】
        df_price.to_csv(cache_file, index=False)
        return df_price

# ----------------- 数据流水线 -----------------
def fetch_fundamental_data(tickers):
    
    # 【核心防御】：定义缓存文件名，并检查文件是否存在
    cache_file = f"cache_fund_{config.MARKET}.csv"
    if os.path.exists(cache_file):
        print(f">>> [1/6] 🟢 命中本地缓存！直接读取 {cache_file}，零网络请求，彻底免疫封禁...")
        return pd.read_csv(cache_file)
        
    # ==================== 美股通道 ====================
    if config.MARKET == "US":
        print(">>> [1/6] 正在通过 yfinance 拉取美股底层真实财报...")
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
                print(f"获取 {tic} 美股财务数据时出错: {e}")
                
        if fund_list:
            df_fundamentals = pd.concat(fund_list).reset_index().rename(columns={'index': 'date'})
            df_fundamentals['date'] = pd.to_datetime(df_fundamentals['date']).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=45)
            df_fundamentals['date'] = df_fundamentals['date'].dt.strftime('%Y-%m-%d')
            
            # 【落盘保存】：将下好的数据存为本地文件
            df_fundamentals.to_csv(cache_file, index=False)
            return df_fundamentals
        else:
            return pd.DataFrame()

    # ==================== A 股通道 (真实财报) ====================
    elif config.MARKET == "CN":
        print(">>> [1/6] 正在通过 AKShare 拉取 A 股真实历史财报数据 (智能匹配 ROA, CapEx)...")
        
        fund_list = []
        for tic in tickers:
            symbol = tic.split('.')[0] if '.' in tic else tic
            try:
                df_fin = ak.stock_financial_analysis_indicator(symbol=symbol)
                
                if df_fin is None or df_fin.empty:
                    print(f"⚠️ 警告: {tic} 财报数据为空，跳过")
                    continue
                    
                df_temp = pd.DataFrame()
                date_col = next((c for c in df_fin.columns if '日期' in c or 'date' in c.lower()), None)
                if not date_col:
                    continue
                    
                df_temp['date'] = pd.to_datetime(df_fin[date_col], errors='coerce')
                df_temp['tic'] = tic
                
                roa_col = next((c for c in df_fin.columns if '总资产利润率' in c or 'ROA' in c.upper()), None)
                if roa_col:
                    df_temp['ROA'] = pd.to_numeric(df_fin[roa_col], errors='coerce').fillna(0) / 100.0
                else:
                    net_inc_col = next((c for c in df_fin.columns if '净利润' in c and '增长' not in c and '率' not in c), None)
                    assets_col = next((c for c in df_fin.columns if '总资产' in c and '增长' not in c and '率' not in c and '周转' not in c), None)
                    if net_inc_col and assets_col:
                        net_inc = pd.to_numeric(df_fin[net_inc_col], errors='coerce').fillna(0)
                        assets = pd.to_numeric(df_fin[assets_col], errors='coerce').replace(0, 1)
                        df_temp['ROA'] = net_inc / assets
                    else:
                        df_temp['ROA'] = 0.0  
                        
                capex_col = next((c for c in df_fin.columns if '资本性支出' in c or '建固定资产' in c), None)
                if capex_col:
                    capex = pd.to_numeric(df_fin[capex_col], errors='coerce').fillna(0)
                    df_temp['CapEx'] = capex / 1e9
                else:
                    df_temp['CapEx'] = 0.0  
                    
                df_temp = df_temp.dropna(subset=['date'])
                fund_list.append(df_temp)
                print(f"✅ {tic} 历史真实财报拉取与清洗完成")
                
            except Exception as e:
                print(f"❌ 获取 {tic} 财报出错: {e}")
                
            time.sleep(random.uniform(1.5, 3.5))
            
        if fund_list:
            df_fundamentals = pd.concat(fund_list).reset_index(drop=True)
            df_fundamentals['date'] = df_fundamentals['date'] + pd.Timedelta(days=45)
            df_fundamentals['date'] = df_fundamentals['date'].dt.strftime('%Y-%m-%d')
            
            indicators = getattr(config, 'FUNDAMENTAL_INDICATORS', ['CapEx', 'ROA'])
            for ind in indicators:
                if ind not in df_fundamentals.columns:
                    df_fundamentals[ind] = 0.0
                    
            # 【落盘保存】：将下好的数据存为本地文件
            df_fundamentals.to_csv(cache_file, index=False)
            return df_fundamentals
        else:
            raise ValueError("未能成功获取任何 A 股财报数据，请检查网络！")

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

def build_heterogeneous_dataset(df_price, df_fundamentals):
    import pandas as pd
    print(">>> [3/6] 正在执行时空对齐与异构数据拼接...")
    
    # 将高频的量价数据与低频的财务数据按日期和股票代码对齐合并
    merged_df = pd.merge(df_price, df_fundamentals, on=['date', 'tic'], how='outer')
    merged_df = merged_df.sort_values(['tic', 'date'])
    
    # 财务数据是季度的（中间会有很多天的空缺），使用前向填充和后向填充补齐
    merged_df['CapEx'] = merged_df.groupby('tic')['CapEx'].ffill().bfill()
    merged_df['ROA'] = merged_df.groupby('tic')['ROA'].ffill().bfill()
    
    # 剔除那些只有财报但没有当日股价的非交易日（周末、节假日）
    merged_df = merged_df.dropna(subset=['close']).reset_index(drop=True)
    return merged_df

def feature_engineering(df):
    print(">>> [4/6] 正在计算技术指标与特征工程...")
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=getattr(config, "INDICATORS", getattr(config, "TECH_INDICATORS", ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"])),
        use_vix=False,
        use_turbulence=True,
        user_defined_feature=False,
    )
    processed = fe.preprocess_data(df)
    processed = processed.copy()
    processed = processed.fillna(0)
    processed = processed.replace(np.inf, 0)
    return processed