# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Callbacks to stop early and reduce LR on plateaus
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras.metrics import RootMeanSquaredError 

# %%
df = pd.read_csv('crypto_historical_365days.csv')

# %%
df.head()

# %%
df.drop(['coin_id', 'coin_name', 'market_cap_rank', 'timestamp', 'month'], axis=1, inplace=True)

# %%
df['date'] = pd.to_datetime(df['date'])

# %%
df['year'] = df['date'].dt.year

# %%
df['month'] = df['date'].dt.month

# %%
df.head()

# %%
df_monthly = df.groupby(['month', 'year']).agg(
    **{'avg_price': ('price', 'mean'), 'total_volume': ('volume', 'sum')}
    ).reset_index()

# %%
# Histogram for average price distribution
plt.figure(figsize=(10, 6))
sns.histplot(df_monthly['avg_price'], kde=True)
plt.title('Distribution of Average Price per Month')
plt.xlabel('Average Price')
plt.ylabel('Frequency')
plt.show()

# %%
# Box plot for total volume
plt.figure(figsize=(10, 6))
sns.boxplot(x=df_monthly['total_volume'])
plt.title('Box Plot of Total Volume per Month')
plt.xlabel('Total Volume')
plt.show()

# %%
# Time series plot for average price
plt.figure(figsize=(12, 6))
sns.lineplot(x='month', y='avg_price', data=df_monthly, marker='o')
plt.title('Average Price Trend Over Months')
plt.xlabel('Month')
plt.ylabel('Average Price')
plt.xticks(rotation=45)
plt.show()

# %%
# Select numeric columns for correlation and other numeric analyses
numeric_df = df.select_dtypes(include=[np.number])

if numeric_df.shape[1] >= 4:
    # Correlation heatmap
    plt.figure(figsize=(12, 8))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap of Numeric Features in Historical Data')
    plt.show()
else:
    print('Not enough numeric columns for a correlation heatmap.')

# Pair plot for a subset of numeric features
sample_numeric = numeric_df[['price', 'volume', 'daily_return', 'market_cap']].dropna()
sns.pairplot(sample_numeric.sample(min(100, sample_numeric.shape[0])))
plt.suptitle('Pair Plot of Selected Numeric Features', y=1.02)
plt.show()

# Histogram for daily return
plt.figure(figsize=(10, 6))
sns.histplot(df['daily_return'].dropna(), kde=True)
plt.title('Distribution of Daily Returns')
plt.xlabel('Daily Return')
plt.ylabel('Frequency')
plt.show()

# %%
df.set_index('date', inplace=True)
df.sort_index(inplace=True)

# %%

df.head()
# %%
df.drop(['price_ma7', 'price_ma30', 'volatility_7d', 'year', 'month', 'cumulative_return'], axis=1, inplace=True)

# %%
df = pd.get_dummies(df, columns=['symbol'], drop_first=True)
# Clean invalid values after preprocessing
df.replace([np.inf, -np.inf], np.nan, inplace=True)
# Drop any rows with missing target or features
df.dropna(inplace=True)

# %%
X = df.drop('daily_return', axis=1).astype('float32')
y = df['daily_return'].astype('float32')
# %%
# Chronological train/val/test split to avoid time leakage
n = len(X)
train_end = int(n * 0.6)
val_end = int(n * 0.8)

X_train_raw = X.iloc[:train_end]
y_train_raw = y.iloc[:train_end]

X_val_raw = X.iloc[train_end:val_end]
y_val_raw = y.iloc[train_end:val_end]

X_test_raw = X.iloc[val_end:]
y_test_raw = y.iloc[val_end:]

# Scale features using train-only fit
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)
X_test = scaler.transform(X_test_raw)

# Create fixed-length sequences for the LSTM
window_size = 30  # use last 30 time steps to predict the next target
def make_sequences(X_array, y_array, window):
    X_seq = []
    y_seq = []
    for i in range(len(X_array) - window):
        X_seq.append(X_array[i:i+window])
        y_seq.append(y_array[i+window])
    return np.array(X_seq), np.array(y_seq)

X_train_seq, y_train_seq = make_sequences(X_train, y_train_raw.values, window_size)
X_val_seq, y_val_seq = make_sequences(X_val, y_val_raw.values, window_size)
X_test_seq, y_test_seq = make_sequences(X_test, y_test_raw.values, window_size)

# Cast to float32 and ensure finiteness to avoid NaN losses
X_train_seq = X_train_seq.astype(np.float32)
X_val_seq = X_val_seq.astype(np.float32)
X_test_seq = X_test_seq.astype(np.float32)
y_train_seq = y_train_seq.astype(np.float32)
y_val_seq = y_val_seq.astype(np.float32)
y_test_seq = y_test_seq.astype(np.float32)

X_train_seq = np.nan_to_num(X_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
X_val_seq = np.nan_to_num(X_val_seq, nan=0.0, posinf=0.0, neginf=0.0)
X_test_seq = np.nan_to_num(X_test_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_train_seq = np.nan_to_num(y_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_val_seq = np.nan_to_num(y_val_seq, nan=0.0, posinf=0.0, neginf=0.0)
y_test_seq = np.nan_to_num(y_test_seq, nan=0.0, posinf=0.0, neginf=0.0)

# %%
# Print sequence counts and shapes for sanity checks.
print('training sequences:', len(X_train_seq))
print('validation sequences:', len(X_val_seq))
print('test sequences:', len(X_test_seq))
print('sequence window:', window_size)
print('num features:', X_train_seq.shape[2])


# %%
model = Sequential()
model.add(LSTM(64, activation='tanh', input_shape=(window_size, X_train_seq.shape[2])))
model.add(Dropout(0.3))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(1, activation='linear'))
# compiled below with MAE/RMSE

# %%
# Configure optimizer, loss, and metrics for regression.
# Optimizer:
# - Adam(learning_rate=0.001): 0.001 is the common default; works well for many tabular tasks. Lower if unstable.
optimizer = Adam(learning_rate=0.001, clipnorm=1.0)

# Compile the model:
# - loss='mae': Mean Absolute Error is robust to outliers and interpretable in target units.
# - metrics=[RootMeanSquaredError(name='rmse'), 'mae']: report RMSE (sensitive to larger errors) and MAE alongside loss.
model.compile(loss='mae', optimizer=optimizer, metrics=[RootMeanSquaredError(name='rmse'), 'mae'])


# %%
# Callbacks to improve training stability and generalization.
# EarlyStopping:
# - monitor='val_mae': track validation MAE (align with training objective) to decide when to stop.
# - patience=10: wait up to 10 epochs without improvement before stopping (tunable).
# - restore_best_weights=True: revert to weights from the best (lowest) val_mae epoch.
early_stopping = EarlyStopping(monitor='val_mae', patience=50, restore_best_weights=True)

# ReduceLROnPlateau:
# - monitor='val_mae': reduce LR when validation MAE plateaus.
# - factor=0.5: halve the learning rate upon plateau.
# - patience=5: wait 5 epochs without improvement before reducing LR.
# - min_lr=1e-6: do not reduce below this minimum to avoid excessively tiny steps.
# - verbose=1: print a message when LR is reduced for visibility in logs.
reduce_lr = ReduceLROnPlateau(monitor='val_mae', factor=0.5, patience=5, min_lr=1e-6, verbose=1)


# %%
history = model.fit(
    X_train_seq,
    y_train_seq,
    epochs=100,
    batch_size=32,
    validation_data=(X_val_seq, y_val_seq),
    callbacks=[early_stopping, reduce_lr],
    shuffle=False,
    verbose=1
)

# %%
test_loss, test_rmse, test_mae = model.evaluate(X_test_seq, y_test_seq, verbose=0)
print(f'Test MAE (loss): {test_loss:.4f}, Test RMSE: {test_rmse:.4f}, Test MAE (metric): {test_mae:.4f}')


