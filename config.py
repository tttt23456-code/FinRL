# config.py

# ================= 1. 股票池与基础设置 =================
MARKET = "CN"  # 切换开关："US" 或 "CN"

# 针对不同市场准备不同的股票池
if MARKET == "US":
    TICKERS = ["AMD", "TSM", "ASML", "SNPS", "CDNS"]
elif MARKET == "CN":
    # A股通常需要后缀，如 .SH (上交所), .SZ (深交所)
    # 可以利用你的硬科技投资背景，测试半导体/信创相关的标的池
    TICKERS = ["600519.SH", "688981.SH", "002371.SZ", "688041.SH", "688256.SH"] # 举例：贵州茅台(压舱石) +中国软件、上海贝岭、北方华创、海光信息
START_DATE = "2021-01-01"
END_DATE = "2026-12-31"
PERIOD = "5y" # 或者具体的起止日期
INITIAL_CAPITAL = 1_000_000.0

# ================= 2. 调优与环境开关 =================
FAST_DEBUG = True # False True
DEBUG_STEPS = 100
FULL_STEPS = 100000
CAPEX_SCALE = 1e9
REWARD_SCALING = 1e-6 if FAST_DEBUG else 1e-5

_steps = DEBUG_STEPS if FAST_DEBUG else FULL_STEPS

# ================= 3. 模型超参数配置 =================
# ==================== 3. 模型超参数配置 ====================
A2C_model_kwargs = {"n_steps": 5, "ent_coef": 0.005, "learning_rate": 0.0007}
PPO_model_kwargs = {"ent_coef": 0.01, "n_steps": 2048, "learning_rate": 0.00025, "batch_size": 128}
DDPG_model_kwargs = {
    "action_noise": "ornstein_uhlenbeck", 
    "buffer_size": 10000, 
    "learning_rate": 1e-4, 
    "batch_size": 64
}
TD3_model_kwargs = {
    "action_noise": "ornstein_uhlenbeck",
    "buffer_size": 20000,
    "learning_rate": 1e-4,
    "batch_size": 128
}
SAC_model_kwargs = {}

timesteps_dict = {
    'a2c': _steps, 'ppo': _steps, 'ddpg': _steps, 'td3': _steps, 'sac': _steps
}

# ================= 4. 特征与因子列表 =================
TECH_INDICATORS = ["macd", "rsi_30", "cci_30", "dx_30"] # 补充你原有的列表
FUNDAMENTAL_INDICATORS = ["CapEx", "ROA"] # 补充你原有的列表