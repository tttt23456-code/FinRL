# config.py

# ================= 1. 股票池与基础设置 =================
MARKET = "CN"  # 切换开关："US" 或 "CN"

if MARKET == "US":
    TICKERS = ["AMD", "TSM", "ASML", "SNPS", "CDNS"]
elif MARKET == "CN":
    # 贵州茅台、比亚迪、中证500ETF、科创50ETF、工商银行
    TICKERS = ["600519.SH", "002594.SZ", "510500.SH", "588000.SH", "601398.SH"]

# 标的名称映射（用于每日信号表中文展示）
TICKER_NAMES = {
    "600519.SH": "贵州茅台",
    "002594.SZ": "比亚迪",
    "510500.SH": "中证500ETF",
    "588000.SH": "科创50ETF",
    "601398.SH": "工商银行",
}

# 标识哪些是 ETF（AKShare 拉取个股和 ETF 的接口不同）
ETF_TICKERS = {"510500.SH", "588000.SH"}

START_DATE = "2021-01-01"
END_DATE = "2026-12-31"
PERIOD = "5y"
INITIAL_CAPITAL = 1_000_000.0
REAL_CAPITAL = 200_000.0  # 你的实际初始资金（30万），用于计算每日配置金额
# 每日低频信号过滤阈值（范围 0~1，越大越保守、交易越低频）
SIGNAL_THRESHOLD = 0.25

# ================= 2. 调优与环境开关 =================
FAST_DEBUG = False  # 正式训练设为 False；想快速跑通测试可改为 True
DEBUG_STEPS = 2000
FULL_STEPS = 50000
CAPEX_SCALE = 1e9
REWARD_SCALING = 1e-4

_steps = DEBUG_STEPS if FAST_DEBUG else FULL_STEPS

# ================= 3. 模型超参数配置 =================
A2C_model_kwargs = {"n_steps": 5, "ent_coef": 0.005, "learning_rate": 0.0007}
PPO_model_kwargs = {"ent_coef": 0.01, "n_steps": 2048, "learning_rate": 0.00025, "batch_size": 128}
DDPG_model_kwargs = {
    "action_noise": "ornstein_uhlenbeck",
    "buffer_size": 10000,
    "learning_rate": 1e-4,
    "batch_size": 64,
}
TD3_model_kwargs = {
    "action_noise": "ornstein_uhlenbeck",
    "buffer_size": 20000,
    "learning_rate": 1e-4,
    "batch_size": 128,
}
SAC_model_kwargs = {}

timesteps_dict = {
    "a2c": _steps, "ppo": _steps, "ddpg": _steps, "td3": _steps, "sac": _steps
}

# ================= 4. 特征与因子列表 =================
TECH_INDICATORS = ["macd", "rsi_30", "cci_30", "dx_30"]
FUNDAMENTAL_INDICATORS = ["CapEx", "ROA"]