# %%  # Cell marker used by VSCode/Jupyter; no execution effect in plain Python scripts.

# Imports: numerical computing, data handling, visualization, preprocessing, model building, training control, metrics.
import numpy as np  # Core numerical array operations; used for sequence construction and dtype conversions
import pandas as pd  # Tabular data handling; CSV I/O, groupby aggregations, datetime processing
import matplotlib.pyplot as plt  # Matplotlib plotting backend for figures
import seaborn as sns  # Statistical visualization; provides high-level plots like histplot, lineplot, heatmap
from sklearn.preprocessing import MinMaxScaler  # Scales features to [0,1]; suitable for LSTM stability when ranges vary
from sklearn.model_selection import train_test_split  # Imported but not used here (we do chronological splits manually)
from sklearn.preprocessing import MinMaxScaler  # Duplicate import; functional but redundant
from tensorflow.keras.models import Sequential  # Sequential container for stacking layers in order
from tensorflow.keras.layers import LSTM, Dense, Dropout  # LSTM for sequence modeling; Dense for fully-connected; Dropout for regularization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Callbacks to stop early and reduce LR on plateaus
from tensorflow.keras.optimizers import Adam  # Adaptive optimizer; good default for deep learning
from tensorflow.keras.metrics import RootMeanSquaredError  # RMSE metric to complement MAE (sensitive to larger errors)

# %%
# Load time series dataset (crypto price/volume history).
# Parameter: 'crypto_historical_365days.csv' is a relative path; default CSV options suffice.
df = pd.read_csv('crypto_historical_365days.csv')  # Reads historical crypto data (365 days) into a DataFrame

# %%
# Quick preview when run interactively (VSCode/Jupyter). In scripts, this computes and discards the head.
df.head()  # Displays first rows for sanity checks in notebooks

# %%
# Drop columns not needed for modeling or derived later.
# Parameters: axis=1 indicates column-wise drop; inplace=True mutates df directly to save memory/copies.
df.drop(['coin_id', 'coin_name', 'market_cap_rank', 'timestamp', 'month'], axis=1, inplace=True)  # Remove identifier/meta columns

# %%
# Ensure date column is in datetime dtype for time-based operations.
df['date'] = pd.to_datetime(df['date'])  # Converts string timestamps into pandas datetime objects

# %%
# Extract year from date for aggregations/plots.
df['year'] = df['date'].dt.year  # Convenience feature for grouping/visualization

# %%
# Extract numeric month from date for aggregations/plots.
df['month'] = df['date'].dt.month  # Convenience feature; integer month 1..12

# %%
# Preview transformed frame interactively.
df.head()  # Verifies new columns (year, month)

# %%
# Monthly aggregation to compute derived features for EDA (not used in modeling below).
# - avg_price: mean of 'price' per (month, year)
# - total_volume: sum of 'volume' per (month, year)
# .reset_index() flattens the multi-index to columns for plotting.
df_monthly = df.groupby(['month', 'year']).agg(
    **{'avg_price': ('price', 'mean'), 'total_volume': ('volume', 'sum')}
).reset_index()

# %%
# Histogram of monthly average price distribution for EDA.
# Parameters: figsize=(10,6) sets a readable figure size; kde=True overlays kernel density estimate.
plt.figure(figsize=(10, 6))
sns.histplot(df_monthly['avg_price'], kde=True)  # Visualizes distribution; KDE smooths the histogram
plt.title('Distribution of Average Price per Month')
plt.xlabel('Average Price')
plt.ylabel('Frequency')
plt.show()  # Render the plot (blocking in some environments)

# %%
# Box plot of monthly total volume to assess spread/outliers.
# Parameters: figsize defines canvas; seaborn infers whiskers/outliers automatically.
plt.figure(figsize=(10, 6))
sns.boxplot(x=df_monthly['total_volume'])  # Box plot on the x-axis (univariate)
plt.title('Box Plot of Total Volume per Month')
plt.xlabel('Total Volume')
plt.show()

# %%
# Time series plot of average price over months (aggregated).
# Parameters: marker='o' draws points at each month to highlight observations.
plt.figure(figsize=(12, 6))
sns.lineplot(x='month', y='avg_price', data=df_monthly, marker='o')  # Simple line chart for monthly averages
plt.title('Average Price Trend Over Months')
plt.xlabel('Month')
plt.ylabel('Average Price')
plt.xticks(rotation=45)  # Rotate ticks for readability if many labels
plt.show()

# %%
# Select numeric columns for correlation analysis. This excludes categorical/object types.
numeric_df = df.select_dtypes(include=[np.number])  # Filters numeric dtypes (floats/ints)

# Only generate a correlation heatmap if we have enough numeric columns (>= 4).
if numeric_df.shape[1] >= 4:
    # Correlation heatmap across numeric features to detect linear relationships.
    # Parameters: annot=True writes correlation values; cmap sets color map; fmt rounds values.
    plt.figure(figsize=(12, 8))
    corr = numeric_df.corr()  # Pearson correlation matrix by default
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap of Numeric Features in Historical Data')
    plt.show()
else:
    print('Not enough numeric columns for a correlation heatmap.')

# Pair plot among a subset of numeric features to visualize pairwise relationships.
# Parameters: sample at most 100 points to keep plot readable; dropna removes missing rows.
sample_numeric = numeric_df[['price', 'volume', 'daily_return', 'market_cap']].dropna()  # Focused subset for pair plots
sns.pairplot(sample_numeric.sample(min(100, sample_numeric.shape[0])))  # Downsample to keep rendering fast
plt.suptitle('Pair Plot of Selected Numeric Features', y=1.02)  # Title offset above the figure
plt.show()

# Histogram of daily returns to examine distribution (skewness/heavy tails).
plt.figure(figsize=(10, 6))
sns.histplot(df['daily_return'].dropna(), kde=True)  # KDE provides smoother view of return distribution
plt.title('Distribution of Daily Returns')
plt.xlabel('Daily Return')
plt.ylabel('Frequency')
plt.show()

# %%
# Set datetime index and sort chronologically to preserve time order for sequence modeling.
df.set_index('date', inplace=True)  # Indexing by date enables time-aware slicing/resampling
df.sort_index(inplace=True)  # Ensures ascending chronological order (critical for time series splits)

# %%
# Preview post-indexing interactively.
df.head()  # Shows index as datetime

# %%
# Drop engineered features not used directly in the LSTM or redundant after transformations.
# Removing moving averages/volatility that could leak future info if not carefully constructed.
df.drop(['price_ma7', 'price_ma30', 'volatility_7d', 'year', 'month', 'cumulative_return'], axis=1, inplace=True)

# %%
# One-hot encode 'symbol' to capture categorical identity without imposing ordinality.
# Parameters: drop_first=True avoids the dummy variable trap by removing the first category.
df = pd.get_dummies(df, columns=['symbol'], drop_first=True)

# Clean invalid values after preprocessing:
df.replace([np.inf, -np.inf], np.nan, inplace=True)  # Replace infinities with NaN (may arise from returns/log transforms)

# Drop any rows with missing target or features to ensure model input is clean.
df.dropna(inplace=True)  # Conservative approach; alternative is imputation

# %%
# Separate features and target for supervised learning.
# Cast to float32 to reduce memory footprint and match TensorFlow default dtypes.
X = df.drop('daily_return', axis=1).astype('float32')  # Features: all columns except target
y = df['daily_return'].astype('float32')               # Target: next-step daily return (regression)

# %%
# Chronological train/val/test split to avoid time leakage (no random shuffling).
# Ratios: 60% train, 20% validation, 20% test — typical practice for time series.
n = len(X)
train_end = int(n * 0.6)  # 60% cutoff index
val_end = int(n * 0.8)    # 80% cutoff index (20% validation between train and test)

# Slice partitions by index ranges to preserve chronological order.
X_train_raw = X.iloc[:train_end]
y_train_raw = y.iloc[:train_end]

X_val_raw = X.iloc[train_end:val_end]
y_val_raw = y.iloc[train_end:val_end]

X_test_raw = X.iloc[val_end:]
y_test_raw = y.iloc[val_end:]

# %%
# Scale features with MinMaxScaler fitted only on the training data to avoid leakage.
# MinMaxScaler maps each feature to [0,1], which stabilizes LSTM training with bounded inputs.
scaler = MinMaxScaler()           # Default feature_range=(0,1) suffices; set different ranges if needed
X_train = scaler.fit_transform(X_train_raw)  # Fit scaling parameters on training period only
X_val = scaler.transform(X_val_raw)          # Apply same scaling to validation
X_test = scaler.transform(X_test_raw)        # Apply same scaling to test

# %%
# Create fixed-length sequences (windows) of past observations as LSTM inputs.
# window_size determines how many past time steps are used to predict the next target.
window_size = 30  # Use last 30 time steps (~one month), balancing context and computational cost

def make_sequences(X_array, y_array, window):
    """
    Construct overlapping sequences from arrays:
    - For each index i from 0 to len(X_array) - window - 1,
      X_seq[i] = X_array[i : i + window]
      y_seq[i] = y_array[i + window]
    This aligns each input sequence of length 'window' with the next time step's target.
    """
    X_seq = []  # List to accumulate input sequences
    y_seq = []  # List to accumulate aligned next-step targets
    for i in range(len(X_array) - window):
        # Collect window of features [i, i+1, ..., i+window-1]
        X_seq.append(X_array[i:i+window])
        # Next-step target at position i+window (one-step-ahead prediction)
        y_seq.append(y_array[i+window])
    return np.array(X_seq), np.array(y_seq)  # Convert lists to numpy arrays for model input

# Build train/val/test sequence tensors aligned with targets using the fixed window size.
X_train_seq, y_train_seq = make_sequences(X_train, y_train_raw.values, window_size)
X_val_seq, y_val_seq = make_sequences(X_val, y_val_raw.values, window_size)
X_test_seq, y_test_seq = make_sequences(X_test, y_test_raw.values, window_size)

# %%
# Cast all arrays to float32 (TensorFlow default) and sanitize any non-finite values.
# Ensuring finiteness prevents NaN losses or gradient explosions during training.
X_train_seq = X_train_seq.astype(np.float32)
X_val_seq = X_val_seq.astype(np.float32)
X_test_seq = X_test_seq.astype(np.float32)
y_train_seq = y_train_seq.astype(np.float32)
y_val_seq = y_val_seq.astype(np.float32)
y_test_seq = y_test_seq.astype(np.float32)

# Replace NaN and infinite values with zeros to guarantee numerical stability.
X_train_seq = np.nan_to_num(X_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
X_val_seq = np.nan_to_num(X_val_seq, nan=0.0, posinf=0.0, neginf=0.0)
X_test_seq = np.nan_to_num(X_test_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_train_seq = np.nan_to_num(y_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_val_seq = np.nan_to_num(y_val_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_test_seq = np.nan_to_num(y_test_seq, nan=0.0, posinf=0.0, neginf=0.0)

# %%
# Print sequence counts and shapes for sanity checks.
print('training sequences:', len(X_train_seq))  # Number of windows in train
print('validation sequences:', len(X_val_seq))  # Number of windows in validation
print('test sequences:', len(X_test_seq))       # Number of windows in test
print('sequence window:', window_size)          # Window length used
print('num features:', X_train_seq.shape[2])    # Feature dimensionality per time step

# %%
# Define LSTM-based regression model for next-step return prediction.
# Architecture:
# - LSTM(64, activation='tanh'): 64 units provide moderate capacity; tanh is the standard LSTM activation for cell/output.
#   input_shape=(window_size, num_features) defines sequence length and feature dimension.
# - Dropout(0.3): regularization among recurrent outputs to reduce overfitting.
# - Dense(32, relu): project sequence representation to a compact feature space.
# - Dropout(0.2): lighter regularization to preserve representational power.
# - Dense(1, linear): single continuous output for regression (next-step daily_return).
model = Sequential()
model.add(LSTM(64, activation='tanh', input_shape=(window_size, X_train_seq.shape[2])))  # 64 units balance expressivity vs. overfit
model.add(Dropout(0.3))  # 30% dropout to reduce overfitting on temporal patterns
model.add(Dense(32, activation='relu'))  # Nonlinear projection to a 32-dim hidden space
model.add(Dropout(0.2))  # Slightly lower dropout deeper in the network
model.add(Dense(1, activation='linear'))  # Linear activation preserves continuous range for regression
# compiled below with MAE/RMSE

# %%
# Configure optimizer, loss, and metrics for regression.
# Optimizer:
# - Adam(learning_rate=0.001, clipnorm=1.0):
#   LR=0.001 is a common default; clipnorm=1.0 caps gradient norm to stabilize training on sequences.
optimizer = Adam(learning_rate=0.001, clipnorm=1.0)  # Clip gradients to avoid exploding gradients in recurrent nets

# Compile the model:
# - loss='mae': Mean Absolute Error is robust to outliers and directly interpretable (average absolute difference).
# - metrics=[RootMeanSquaredError(name='rmse'), 'mae']: RMSE penalizes larger errors; MAE mirrors the loss for tracking.
model.compile(loss='mae', optimizer=optimizer, metrics=[RootMeanSquaredError(name='rmse'), 'mae'])

# %%
# Callbacks to improve training stability and generalization.
# EarlyStopping:
# - monitor='val_mae': stop when validation MAE stops improving (aligns with training objective).
# - patience=50: allow up to 50 epochs without improvement; time series often converge slowly.
# - restore_best_weights=True: rollback to best epoch's weights to avoid post-plateau degradation.
early_stopping = EarlyStopping(monitor='val_mae', patience=50, restore_best_weights=True)

# ReduceLROnPlateau:
# - monitor='val_mae': reduce LR when validation MAE plateaus.
# - factor=0.5: halve the learning rate to take finer steps.
# - patience=5: wait 5 epochs of no improvement before reducing LR.
# - min_lr=1e-6: floor to avoid excessively tiny LR that stalls learning.
# - verbose=1: log LR reductions to the console.
reduce_lr = ReduceLROnPlateau(monitor='val_mae', factor=0.5, patience=5, min_lr=1e-6, verbose=1)

# %%
# Train the model with explicit validation sequences.
# Parameters:
# - epochs=100: upper bound on training duration; EarlyStopping typically halts earlier if no progress.
# - batch_size=32: common batch size balancing GPU utilization and gradient noise.
# - validation_data=(X_val_seq, y_val_seq): fixed validation set to measure generalization per epoch.
# - callbacks=[early_stopping, reduce_lr]: apply training safeguards and LR scheduling.
# - shuffle=False: preserve chronological order of sequences within each epoch (important for time series).
# - verbose=1: print per-epoch progress logs.
history = model.fit(
    X_train_seq,                 # Input sequences (train)
    y_train_seq,                 # Next-step targets (train)
    epochs=100,                  # Maximum epochs
    batch_size=32,               # Mini-batch size
    validation_data=(X_val_seq, y_val_seq),  # Fixed validation split
    callbacks=[early_stopping, reduce_lr],   # ES + LR scheduling
    shuffle=False,               # Do not shuffle sequence order; keeps temporal coherence
    verbose=1                    # Console logs per epoch
)

# %%
# Evaluate on the held-out test sequences to estimate generalization performance.
# Returns: [loss (MAE), rmse (metric), mae (metric)]
# - verbose=0: suppress batch logs for concise output.
test_loss, test_rmse, test_mae = model.evaluate(X_test_seq, y_test_seq, verbose=0)
print(f'Test MAE (loss): {test_loss:.4f}, Test RMSE: {test_rmse:.4f}, Test MAE (metric): {test_mae:.4f}')

# Notes:
# - If underfitting: increase LSTM units (e.g., 128), increase window_size, or train longer.
# - If overfitting: increase dropout, add L2 regularization, or reduce Dense(32) capacity.
# - If training is unstable: lower LR (e.g., 3e-4), increase clipnorm, or try StandardScaler if MinMaxScaler causes saturation.
