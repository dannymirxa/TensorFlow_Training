# %% [markdown]
# This is a Markdown-style header for notebook-style tooling (VSCode/Jupyter).
# It documents changes and rationale; it is not executed by Python.

# ### What changed
# 
# 1. Stabilized inputs
#     1.1 Added StandardScaler after the train/test split so optimization isn’t dominated by large-scale features (e.g., salary).
# 2. Corrected and regularized the network
#     2.1 Only the first Dense layer defines the input dimension.
#     2.2 Added Dropout for regularization to reduce overfitting.
# 3. Safer optimization and controlled training
#     3.1 Switched to Adam with a learning rate chosen for stability on regression.
#     3.2 Added EarlyStopping (restore best weights) and ReduceLROnPlateau on validation metrics.
#     3.3 Limited epochs and set a reasonable batch size.
# 4. Explicit test evaluation at the end
#     4.1 Prints appropriate regression metrics (MAE/RMSE) and R².
# 
# ### Why this fixes worsening accuracy
# - Regression should not track classification accuracy; using proper loss/metrics (MAE/RMSE) yields meaningful convergence signals.
# - Feature scaling improves gradient conditioning.
# - Regularization and LR scheduling help avoid overfitting and optimize training dynamics.

# %%
# Imports: data handling, preprocessing, model building, and metrics/callbacks.
import pandas as pd  # Pandas DataFrame utilities for loading and manipulating tabular data
from sklearn.model_selection import train_test_split  # Utility to split data into train/val/test sets
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Label encoding for categoricals; scaling for numerics
from sklearn.metrics import accuracy_score, r2_score  # accuracy_score imported but not used; r2_score for regression goodness-of-fit
from tensorflow.keras.models import Sequential, load_model  # Sequential model container; load_model for future reuse
from tensorflow.keras.layers import Dense, Dropout  # Dense (fully connected) layers and Dropout regularization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Callbacks to stop early and reduce LR on plateaus
from tensorflow.keras.optimizers import Adam  # Adam optimizer (adaptive learning rate)
from tensorflow.keras.metrics import RootMeanSquaredError  # RMSE metric for regression quality

# %%
# Load the dataset from CSV.
# Parameter: 'synthetic-employee-dataset.csv' is the relative file path to the data file.
df = pd.read_csv('synthetic-employee-dataset.csv')

# %%
# Quick preview of the top rows for sanity checks during development.
# In a script this returns a DataFrame that is not assigned; in notebooks it displays a table.
df.head()

# %%
# Limit the dataset to the first 10,000 rows.
# Reason: control runtime/memory for experiments; change/remove for full-dataset training.
# Parameters: iloc[:10000, :] selects first 10,000 rows and all columns.
df = df.iloc[:10000, :]

# %%
# Define the list of numeric features used as inputs to the model.
# These features capture tenure, compensation, satisfaction, workload, sentiment, overtime, training,
# role complexity, and career progression signals relevant to burnout risk.
features = [
    'tenure_months',
    'salary',
    'satisfaction_score',
    'workload_score',
    'team_sentiment',
    'overtime_hours',
    'training_participation',
    'role_complexity_score',
    'career_progression_score'
]

# %%
# Prepare label encoders for categorical columns we want to include as numeric inputs.
# LabelEncoder maps categories to integer codes (0..n-1). One-hot encoding is often preferred,
# but label encoding is simple and compact for quick baselines.
le_level = LabelEncoder()
le_dept = LabelEncoder()

# %%
# Fit encoders on their respective columns and transform to integer codes.
# .astype(str): ensures categorical text consistency (avoids issues if there are mixed types).
df['job_level_encoded'] = le_level.fit_transform(df['job_level'].astype(str))
df['department_encoded'] = le_dept.fit_transform(df['department'].astype(str))

# %%
# Add the encoded categorical columns to the feature list so they become part of the model inputs.
features.extend(['job_level_encoded', 'department_encoded'])

# %%
# Build the feature matrix X and the regression target y.
# .fillna(0): simple imputation strategy to avoid NaNs in features; consider better imputation for production.
# y is continuous burnout_risk (regression target).
X = df[features].fillna(0)
y = df['burnout_risk']

# %%
# Optional shape check in notebooks; in a script this computes and discards the shape tuple.
X.shape

# %%
# Split data: first into train_full and test sets.
# Parameters:
# - test_size=0.2: reserve 20% for final evaluation (typical default).
# - random_state=42: makes the split reproducible; 42 is a common convention.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Make a validation split from the training data (no stratify for regression on continuous targets).
# Parameters:
# - test_size=0.2: 20% of the training set becomes validation (~16% of overall data).
# - random_state=42: reproducible split for comparable experiments.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

# Scale features to stabilize optimization: fit on train only to avoid leakage, then transform val/test.
# StandardScaler: centers each feature (mean=0) and scales to unit variance (std=1).
scaler = StandardScaler()                 # No parameters: standard behavior suffices for most tabular regression
X_train = scaler.fit_transform(X_train)   # fit_transform: learn scaling params on training data, then apply
X_val = scaler.transform(X_val)           # transform: apply the same scaling to validation data
X_test = scaler.transform(X_test)         # transform: apply the same scaling to test data

# %%
# Print counts to confirm split sizes at runtime (sanity checks).
print('training samples:', len(X_train))
print('validation samples:', len(X_val))
print('test samples:', len(X_test))

# %%
# Define the regression model architecture using a simple feedforward network.
model = Sequential()  # Sequential: stack layers in order for a straightforward MLP

# First hidden layer:
# - Dense(33): 33 units provide moderate capacity; tune based on validation curves.
# - input_dim=X_train.shape[1]: number of input features; required only on the first layer.
# - activation='relu': ReLU is a standard, stable nonlinearity for hidden layers.
model.add(Dense(33, input_dim=X_train.shape[1], activation='relu'))

# Dropout(0.3): randomly drops 30% of units during training to reduce overfitting; 0.3 is a moderate strength.
model.add(Dropout(0.3))

# Second hidden layer:
# - Dense(11): smaller layer to reduce capacity deeper into the network.
# - activation='relu': continue using ReLU for stable gradients.
model.add(Dense(11, activation='relu'))

# Dropout(0.2): slightly less aggressive dropout deeper in the network to keep representational power.
model.add(Dropout(0.2))

# Output layer for regression:
# - Dense(1): single continuous output for burnout_risk prediction.
# - activation='linear': identity mapping suitable for regression; avoids clipping (unlike 'relu' or 'sigmoid').
model.add(Dense(1, activation='linear'))

# %%
# Configure optimizer, loss, and metrics for regression.
# Optimizer:
# - Adam(learning_rate=0.001): 0.001 is the common default; works well for many tabular tasks. Lower if unstable.
optimizer = Adam(learning_rate=0.001)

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
early_stopping = EarlyStopping(monitor='val_mae', patience=10, restore_best_weights=True)

# ReduceLROnPlateau:
# - monitor='val_mae': reduce LR when validation MAE plateaus.
# - factor=0.5: halve the learning rate upon plateau.
# - patience=5: wait 5 epochs without improvement before reducing LR.
# - min_lr=1e-6: do not reduce below this minimum to avoid excessively tiny steps.
# - verbose=1: print a message when LR is reduced for visibility in logs.
reduce_lr = ReduceLROnPlateau(monitor='val_mae', factor=0.5, patience=5, min_lr=1e-6, verbose=1)

# %%
# Train the model with explicit validation data.
# Parameters:
# - epochs=100: upper bound on passes through the training data; EarlyStopping usually halts earlier.
# - batch_size=32: balances convergence speed and gradient noise; common default for tabular data.
# - validation_data=(X_val, y_val): explicit, fixed validation set ensures stable metrics per epoch.
# - callbacks=[early_stopping, reduce_lr]: apply the safeguards during training.
# - verbose=1: print per-epoch progress (0 = silent, 2 = one line per epoch).
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=33,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# %%
# Evaluate on the held-out test set to estimate generalization performance.
# Returns: [loss (MAE), rmse (metric), mae (metric)]
# - verbose=0: suppress batch logs for a clean summary.
test_loss, test_rmse, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f'Test MAE (loss): {test_loss:.4f}, Test RMSE: {test_rmse:.4f}, Test MAE (metric): {test_mae:.4f}')

# Additional regression metric: R² (coefficient of determination).
# - model.predict(...): get continuous predictions on test set.
# - .squeeze(): flatten to 1D for metric function compatibility.
# - r2_score(y_test, y_pred): measures variance explained (1.0 = perfect, 0.0 = mean predictor).
y_pred = model.predict(X_test, verbose=0).squeeze()
r2 = r2_score(y_test, y_pred)
print(f'R^2 score: {r2:.4f}')

# %%
# End of annotated regression script.
# Tips:
# - If underfitting: consider increasing units, reducing dropout, or training longer.
# - If overfitting: consider stronger regularization (more dropout, L2), or early stopping with smaller patience.
# - If training is unstable: try a smaller learning rate (e.g., 3e-4) or normalize the target distribution if skewed.