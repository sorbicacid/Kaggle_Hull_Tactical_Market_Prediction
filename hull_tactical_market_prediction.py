

import os
from pathlib import Path
import datetime

from tqdm import tqdm
from dataclasses import dataclass, asdict

import polars as pl 
import numpy as np
import pandas as pd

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
    # ❌ 移除所有 shift, rolling, ewm 等涉及历史时间窗的操作
    
    # ✅ 改为计算当日不同指标之间的关系
    # 例如：计算不同价格指标的差值、比例，或者波动率与价格的比值
    
    return df.with_columns([
        # 例子：计算 P8 和 P10 的差值 (而不是和昨天的自己比)
        (pl.col("P8") - pl.col("P10")).alias("P8_minus_P10"),
        
        # 例子：用 P12 除以 V1 (价格/波动率)
        (pl.col("P12") / (pl.col("V1") + 1e-6)).alias("Sharpe_Like_Feature"),
        
        # 保持你之前的简单逻辑
        (pl.col("I2") - pl.col("I1")).alias("U1") 
    ]).fill_null(0) # 用0填充空值比直接删除更安全
    # 注意：如果只做列间运算，通常不需要 drop_nulls，除非原始数据就有空值
    
    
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

# 将 Polars DataFrame 转换为 Pandas DataFrame (LightGBM 对 Pandas 支持最成熟)
# 虽然新版 LightGBM 支持 Polars，但为了稳妥建议转一下
X_train_pd = X_train.to_pandas()
y_train_pd = y_train.to_pandas()

model = lgb.LGBMRegressor(
    n_estimators=100,     # 树的数量
    learning_rate=0.05,   # 学习率
    max_depth=5,          # 树深
    random_state=42,
    verbose=-1            # 静默模式
)

model.fit(X_train_pd, y_train_pd)

# ## Prediction Function via Kaggle Server

def predict(test: pl.DataFrame) -> float:
    # 1. 对齐列名
    test = test.rename({'lagged_forward_returns':'target'})
    
    # 2. 生成特征 (调用你已经修改过的 create_example_dataset)
    df: pl.DataFrame = create_example_dataset(test)
    
    # 3. 选择特征列
    X_test: pl.DataFrame = df.select(FEATURES)
    
    # 4. 转为 Pandas (为了和训练时保持格式一致)
    X_test_pd = X_test.to_pandas()
    
    # 5. 直接预测
    # LightGBM 预测出来的是 numpy array
    raw_pred: float = model.predict(X_test_pd)[0]
    
    # 6. 转换信号
    return convert_ret_to_signal(raw_pred, ret_signal_params)

# ## Launch Server

inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))




