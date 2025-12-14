
# Attention:
# Save with GPU enabled kernel for torch GPU support.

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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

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

# ==========================================
# 1. 数据格式转换与特征筛选
# ==========================================

# 转 Pandas
X_train_pd = X_train.to_pandas()
y_train_pd = y_train.to_pandas()

print("🧐 Starting Feature Selection...")

# --- A. 跑一遍特征筛选 ---
X_fs = X_train_pd.copy()
# 简单填充用于筛选
fs_model = cb.CatBoostRegressor(iterations=500, 
                                learning_rate=0.05, 
                                depth=6, 
                                loss_function='RMSE', 
                                random_seed=42, 
                                verbose=0, 
                                allow_writing_files=False)
fs_model.fit(X_fs, y_train_pd)

# 提取重要性
importance = fs_model.get_feature_importance()
imp_df = pd.DataFrame({'Feature': X_fs.columns, 'Importance': importance}).sort_values(by='Importance', ascending=False)

# 找出后 20% 并剔除
threshold = imp_df['Importance'].quantile(0.20)
low_importance_features = imp_df[imp_df['Importance'] <= threshold]['Feature'].tolist()

print(f"🗑️  Dropping {len(low_importance_features)} features.")
print(f"👻 Ignored features details: {low_importance_features}")

# 更新全局特征列表
FEATURES = [f for f in FEATURES if f not in low_importance_features]

# --- B. 【关键修复】应用筛选结果到训练集 ---
# 必须让训练数据和后面的预测数据特征完全一致！
X_train_pd = X_train_pd[FEATURES]
print(f"✅ Training Data Shape after filtering: {X_train_pd.shape}")


# ==========================================
# 2. 准备 LSTM 数据 (GPU加速) - 修复版
# ==========================================
SEQ_LEN = 30
BATCH_SIZE = 1024
EPOCHS = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Computing Device: {DEVICE}")

# 填充空值 & 标准化
X_train_filled = X_train_pd.fillna(0)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_filled)

# 构造序列数据函数
def create_sequences(data, target, seq_len):
    xs, ys = [], []
    limit = 50000
    if len(data) > limit:
        data = data[-limit:]
        target = target[-limit:]
    
    data_array = data
    target_array = target.values if hasattr(target, 'values') else target
    
    for i in range(len(data_array) - seq_len):
        x = data_array[i:(i + seq_len)]
        y = target_array[i + seq_len]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

print("⏳ Generating Sequences for LSTM...")
X_seq, y_seq = create_sequences(X_train_scaled, y_train_pd, SEQ_LEN)

# 转 Tensor
tensor_x = torch.tensor(X_seq, dtype=torch.float32).to(DEVICE)

# 🔴【关键修复】在这里加了 .view(-1, 1)
# 作用：把形状从 [N] 强行变成 [N, 1]，消除 PyTorch 的广播警告
tensor_y = torch.tensor(y_seq, dtype=torch.float32).view(-1, 1).to(DEVICE)

train_loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=BATCH_SIZE, shuffle=True)
print(f"✅ Data Shapes Fixed: X={tensor_x.shape}, y={tensor_y.shape}")


# ==========================================
# 3. 定义与训练 LSTM
# ==========================================
class FinancialLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2):
        super(FinancialLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]) # 取最后一个时间步

input_dim = X_train_scaled.shape[1]
model_lstm = FinancialLSTM(input_dim).to(DEVICE)
optimizer = optim.Adam(model_lstm.parameters(), lr=0.001)
criterion = nn.MSELoss()

print("🚀 Training LSTM on GPU...")
model_lstm.train()
for epoch in range(EPOCHS):
    total_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model_lstm(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(train_loader):.6f}")


# ==========================================
# 4. 训练树模型 (LGBM & CatBoost)
# ==========================================
print("🌲 Training Trees (on filtered features)...")
# LightGBM
model_lgb = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
model_lgb.fit(X_train_pd, y_train_pd)

# CatBoost
model_cat = cb.CatBoostRegressor(iterations=800, learning_rate=0.03, depth=6, loss_function='RMSE', random_seed=42, verbose=0, allow_writing_files=False)
model_cat.fit(X_train_pd, y_train_pd)

print("🎉 All models ready!")


# ==========================================
# 5. 状态化初始化 (修复列对齐)
# ==========================================
train_full = load_trainset()
test_structure = pl.read_csv(DATA_PATH / "test.csv", n_rows=1)
common_cols = [c for c in train_full.columns if c in test_structure.columns]
ignore_cols = ['date_id', 'target', 'lagged_forward_returns', 'market_forward_excess_returns']
history_cols = [c for c in common_cols if c not in ignore_cols]
HISTORY_BUFFER = train_full.select(history_cols).tail(100)


# ==========================================
# 6. 最终预测函数 (含 LSTM + 波动率缩放)
# ==========================================
def predict(test: pl.DataFrame) -> float:
    global HISTORY_BUFFER
    
    # --- 基础数据处理 ---
    current_features = test.select(HISTORY_BUFFER.columns).cast(pl.Float64)
    full_history = pl.concat([HISTORY_BUFFER, current_features], how="vertical")
    df_with_features = create_example_dataset(full_history)
    
    # --- 准备输入数据 ---
    today_row = df_with_features.tail(1)
    # ⚠️ 这里会自动使用筛选后的 FEATURES 列表
    X_test_pd = today_row.select(FEATURES).to_pandas()
    X_test_filled = X_test_pd.fillna(0)
    
    # --- A. 树模型预测 ---
    pred_lgb = model_lgb.predict(X_test_filled)[0]
    pred_cat = model_cat.predict(X_test_filled)[0]
    
    # --- B. LSTM 预测 ---
    # 构造 30 天序列输入
    if len(df_with_features) < SEQ_LEN:
        lstm_input_np = np.zeros((1, SEQ_LEN, input_dim))
    else:
        # 取最后 SEQ_LEN 行，并只选筛选后的特征
        last_seq_df = df_with_features.tail(SEQ_LEN).select(FEATURES).to_pandas().fillna(0)
        last_seq_scaled = scaler.transform(last_seq_df) # 使用之前的 scaler
        lstm_input_np = last_seq_scaled.reshape(1, SEQ_LEN, input_dim)
        
    X_test_tensor = torch.tensor(lstm_input_np, dtype=torch.float32).to(DEVICE)
    model_lstm.eval()
    with torch.no_grad():
        pred_lstm = model_lstm(X_test_tensor).cpu().item()
        
    # --- C. 融合 ---
    # LSTM 权重给高一点
    raw_pred = (0.3 * pred_lgb) + (0.3 * pred_cat) + (0.4 * pred_lstm)
    
    # --- D. 波动率缩放 (非线性优化) ---
    # 尝试读取波动率特征 'vol_20d' (确保 create_example_dataset 里有这个名)
    try:
        current_vol = X_test_pd['vol_20d'].values[0]
    except:
        current_vol = 0.01 
        
    # 风险越大，仓位越小
    scaling = np.clip(0.005 / (current_vol + 1e-6), 0.5, 2.0)
    
    # --- E. 最终输出 ---
    final_signal = raw_pred * scaling * ret_signal_params.signal_multiplier
    
    # 更新缓存
    HISTORY_BUFFER = full_history.tail(100)
    
    # 截断与死区
    if abs(final_signal) < 0.2: final_signal = 0.0
    return np.clip(final_signal + 1, ret_signal_params.min_signal, ret_signal_params.max_signal)

# ## Launch Server

inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))

