

import os
from pathlib import Path
import datetime

from tqdm import tqdm
from dataclasses import dataclass, asdict

import polars as pl 
import numpy as np
import pandas as pd

import catboost as cb
import lightgbm as lgb

import kaggle_evaluation.default_inference_server

# ## Project Directory Structure


import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# ## Configurations

# ============ PATHS ============
DATA_PATH: Path = Path('/kaggle/input/hull-tactical-market-prediction/')

# ============ RETURNS TO SIGNAL CONFIGS ============
MIN_SIGNAL: float = 0.0                         # Minimum value for the daily signal 
MAX_SIGNAL: float = 2.0                         # Maximum value for the daily signal 
SIGNAL_MULTIPLIER: float = 400.0                # Multiplier of the OLS market forward excess returns predictions to signal 


# ## Dataclasses Helpers

@dataclass
class DatasetOutput:
    X_train : pl.DataFrame 
    X_test: pl.DataFrame
    y_train: pl.Series
    y_test: pl.Series

@dataclass(frozen=True)
class RetToSignalParameters:
    signal_multiplier: float 
    min_signal : float = MIN_SIGNAL
    max_signal : float = MAX_SIGNAL

# ## Set the Parameters

ret_signal_params = RetToSignalParameters(
    signal_multiplier= SIGNAL_MULTIPLIER
)


# ## Dataset Loading/Creating Helper Functions

def load_trainset() -> pl.DataFrame:
    """
    Loads and preprocesses the training dataset.

    Returns:
        pl.DataFrame: The preprocessed training DataFrame.
    """
    return (
        pl.read_csv(DATA_PATH / "train.csv")
        .rename({'market_forward_excess_returns':'target'})
        .with_columns(
            pl.exclude('date_id').cast(pl.Float64, strict=False)
        )
        .head(-10)
    )

def load_testset() -> pl.DataFrame:
    """
    Loads and preprocesses the testing dataset.

    Returns:
        pl.DataFrame: The preprocessed testing DataFrame.
    """
    return (
        pl.read_csv(DATA_PATH / "test.csv")
        .rename({'lagged_forward_returns':'target'})
        .with_columns(
            pl.exclude('date_id').cast(pl.Float64, strict=False)
        )
    )

def create_example_dataset(df: pl.DataFrame) -> pl.DataFrame:
    """
    Feature Engineering V2: 引入统计特征和多周期交互
    """
    # 定义窗口大小
    WIN_SHORT = 5   # 短期 (一周)
    WIN_LONG = 20   # 长期 (一月)
    
    return df.with_columns([
        # --- A. 基础动量 (Momentum) - 更加细化 ---
        # 1. 短期收益率 (5天)
        (pl.col("P8") / pl.col("P8").shift(WIN_SHORT) - 1).alias("ret_5d"),
        # 2. 长期收益率 (20天)
        (pl.col("P8") / pl.col("P8").shift(WIN_LONG) - 1).alias("ret_20d"),
        
        # --- B. 波动率特征 (Volatility) - 新增 ---
        # 3. 20日价格波动率 (标准差)
        pl.col("P8").rolling_std(WIN_LONG).alias("vol_20d"),
        
        # --- C. 统计特征 (Statistical) - 核心改进 ---
        # 4. Z-Score: 当前价格偏离均线多少个标准差？
        # 公式: (Price - Mean) / Std
        ((pl.col("P8") - pl.col("P8").rolling_mean(WIN_LONG)) / 
         (pl.col("P8").rolling_std(WIN_LONG) + 1e-6)).alias("price_zscore_20d"),
         
        # --- D. 交互特征 (Interaction) ---
        # 5. 量价互动: 价格变化率 * 成交量 (衡量推动力)
        ((pl.col("P8") / pl.col("P8").shift(1) - 1) * pl.col("V1")).alias("volume_weighted_ret"),
        
        # 6. 宏观对冲: 收益率 - 无风险利率 (Excess Return Proxy)
        (pl.col("E1") - pl.col("I1")).alias("equity_risk_premium"),
        
        # 7. 跨资产价差 (之前保留的)
        (pl.col("P8") - pl.col("P10")).alias("P8_minus_P10")
    ])
    
    
def join_train_test_dataframes(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    """
    Joins two dataframes by common columns and concatenates them vertically.

    Args:
        train (pl.DataFrame): The training DataFrame.
        test (pl.DataFrame): The testing DataFrame.

    Returns:
        pl.DataFrame: A single DataFrame with vertically stacked data from common columns.
    """
    common_columns: list[str] = [col for col in train.columns if col in test.columns]
    
    return pl.concat([train.select(common_columns), test.select(common_columns)], how="vertical")

def split_dataset(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> DatasetOutput: 
    """
    修改后：不再进行 StandardScaler，直接分割 X 和 y。
    """
    # 1. 提取 X (特征)
    X_train = train.select(features)
    X_test = test.select(features)
    
    # 2. 提取 y (目标)
    y_train = train.get_column('target')
    y_test = test.get_column('target')
    
    # 3. 直接返回 (移除了 scaler 相关的所有代码)
    return DatasetOutput(
        X_train = X_train,
        y_train = y_train, 
        X_test = X_test, 
        y_test = y_test
    )

# ## Converting Return Prediction to Signal
# 

def convert_ret_to_signal(ret_arr, params):
    signal = ret_arr * params.signal_multiplier

    # --- 修改开始 ---
    # 1. 增加一个“死区”(Dead Zone)：如果预测值太小，认为是噪音，不做操作
    if abs(signal) < 0.2: 
        signal = 0.0

    # 2. 增加平滑：不要让仓位从 0 直接跳到 2
    # (这需要引入上一日的仓位状态，稍微复杂一点，暂且不表)
    # --- 修改结束 ---

    return np.clip(signal + 1, params.min_signal, params.max_signal)

# ## Looking at the Data

train: pl.DataFrame = load_trainset()
test: pl.DataFrame = load_testset() 
print(train.tail(3)) 
print(test.head(3))

# ## Generating the Train and Test

df: pl.DataFrame = join_train_test_dataframes(train, test)
df = create_example_dataset(df=df) 
train: pl.DataFrame = df.filter(pl.col('date_id').is_in(train.get_column('date_id')))
test: pl.DataFrame = df.filter(pl.col('date_id').is_in(test.get_column('date_id')))

FEATURES: list[str] = [col for col in test.columns if col not in ['date_id', 'target']]

dataset: DatasetOutput = split_dataset(train=train, test=test, features=FEATURES) 

X_train: pl.DataFrame = dataset.X_train
X_test: pl.DataFrame = dataset.X_test
y_train: pl.DataFrame = dataset.y_train
y_test: pl.DataFrame = dataset.y_test

# ## Fitting the Model 

# 转换数据格式 (保持不变，CatBoost 也支持 Pandas)
X_train_pd = X_train.to_pandas()
y_train_pd = y_train.to_pandas()

# --- 模型 1: LightGBM (激进派) ---
print("Training LightGBM...")
model_lgb = lgb.LGBMRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    verbose=-1
)
model_lgb.fit(X_train_pd, y_train_pd)

# --- 模型 2: CatBoost (稳健派) ---
print("Training CatBoost...")
model_cat = cb.CatBoostRegressor(
    iterations=1000,
    learning_rate=0.03,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    verbose=0,                # 设置为 0 不打印刷屏日志，保持清爽
    allow_writing_files=False
)
model_cat.fit(X_train_pd, y_train_pd)

print("✅ Both models trained successfully!")

# ==========================================
# 🚀 状态化系统初始化
# ==========================================

# 1. 加载全量训练集
train_full = load_trainset()

# 2. 【关键修复】确定 HISTORY_BUFFER 应该存哪些列
# 必须保证这些列在 API 传过来的 test 数据里也存在！
# 我们读取 test.csv 的表头来做对比 (只读1行，速度很快)
test_structure = pl.read_csv(DATA_PATH / "test.csv", n_rows=1)

# 取交集：找出既在 Train 里，又在 Test 里的列
common_cols = [c for c in train_full.columns if c in test_structure.columns]

# 排除非特征列 (ID, Target)
# test.csv 里可能有 'lagged_forward_returns'，我们需要排除它
ignore_cols = ['date_id', 'target', 'lagged_forward_returns', 'market_forward_excess_returns']
history_cols = [c for c in common_cols if c not in ignore_cols]

# 3. 初始化 Buffer (只保留安全的列)
HISTORY_BUFFER = train_full.select(history_cols).tail(100)

print(f"History Buffer Initialized. Shape: {HISTORY_BUFFER.shape}")
print(f"Buffer Columns: {HISTORY_BUFFER.columns}")

# ## Prediction Function via Kaggle Server

def predict(test: pl.DataFrame) -> float:
    global HISTORY_BUFFER
    
    # 1. 数据清洗与对齐
    current_features = test.select(HISTORY_BUFFER.columns).cast(pl.Float64)
    
    # 2. 拼接历史
    full_history = pl.concat([HISTORY_BUFFER, current_features], how="vertical")
    
    # 3. 特征计算
    df_with_features = create_example_dataset(full_history)
    
    # 4. 取出今天的数据
    today_row = df_with_features.tail(1)
    X_test_pd = today_row.select(FEATURES).to_pandas()
    
    # ==========================================
    # ⚖️ 核心融合逻辑 (Ensemble)
    # ==========================================
    
    # 获取两个模型的原始预测值
    pred_lgb = model_lgb.predict(X_test_pd)[0]
    pred_cat = model_cat.predict(X_test_pd)[0]
    
    # 加权平均 (Weighted Average)
    # 这里我们给 CatBoost 稍微高一点的权重 (0.6)，因为它在噪声数据上通常更稳
    # 你可以调整这个比例，比如 0.5 vs 0.5
    raw_pred = (0.4 * pred_lgb) + (0.6 * pred_cat)
    
    # ==========================================
    
    # 5. 更新记忆
    HISTORY_BUFFER = full_history.tail(100)
    
    # 6. 输出信号
    return convert_ret_to_signal(raw_pred, ret_signal_params)

# ## Launch Server

inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))

