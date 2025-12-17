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
import pandas as pd  # Pandas DataFrame utilities for loading/manipulating tabular data; alias 'pd' for brevity
from sklearn.model_selection import train_test_split  # Utility to split data into train/val/test sets deterministically
from sklearn.preprocessing import LabelEncoder, StandardScaler  # LabelEncoder for categorical -> integers; StandardScaler for normalization
from sklearn.metrics import accuracy_score, r2_score  # accuracy_score imported but not used; r2_score for regression goodness-of-fit
from tensorflow.keras.models import Sequential, load_model  # Sequential for simple stack of layers; load_model for future reuse
from tensorflow.keras.layers import Dense, Dropout  # Dense = fully connected layer; Dropout = regularization by randomly dropping activations
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Callbacks to stop early and reduce LR on plateaus
from tensorflow.keras.optimizers import Adam  # Adam optimizer (adaptive learning rate, good default)
from tensorflow.keras.metrics import RootMeanSquaredError  # RMSE metric for regression quality

# %%
# Load the dataset from CSV.
# Parameter: 'synthetic-employee-dataset.csv' is a relative path; using default csv parsing options.
df = pd.read_csv('synthetic-employee-dataset.csv')  # Reads entire CSV into a DataFrame

# %%
# Quick preview of the top rows for sanity checks during development.
# In a script this returns a DataFrame that is not assigned; in notebooks it displays a table.
df.head()  # Not stored; helpful when run interactively

# %%
# Limit the dataset to the first 10,000 rows.
# Purpose: control runtime/memory for experiments; change/remove for full-dataset training.
# Parameters: iloc[:10000, :] selects first 10,000 rows and all columns.
df = df.iloc[:10000, :]  # Subsample to keep training fast and predictable

# %%
# Define the list of numeric features used as inputs to the model.
# These features capture tenure, compensation, satisfaction, workload, sentiment, overtime, training,
# role complexity, and career progression signals relevant to burnout risk.
features = [
    'tenure_months',             # Employment tenure in months
    'salary',                    # Compensation magnitude (scaled later)
    'satisfaction_score',        # Self-reported satisfaction
    'workload_score',            # Workload intensity proxy
    'team_sentiment',            # Team sentiment aggregate
    'overtime_hours',            # Overtime hours contributed
    'training_participation',    # Participation in training programs
    'role_complexity_score',     # Complexity of role responsibilities
    'career_progression_score'   # Progression potential/trajectory
]

# %%
# Prepare label encoders for categorical columns we want to include as numeric inputs.
# LabelEncoder maps categories to integer codes (0..n-1). One-hot encoding is often preferred,
# but label encoding is simple and compact for quick baselines.
le_level = LabelEncoder()    # Encoder for job_level categorical feature
le_dept = LabelEncoder()     # Encoder for department categorical feature

# %%
# Fit encoders on their respective columns and transform to integer codes.
# .astype(str): ensures categorical text consistency (avoids issues if there are mixed types).
df['job_level_encoded'] = le_level.fit_transform(df['job_level'].astype(str))      # Learn mapping and transform job_level -> ints
df['department_encoded'] = le_dept.fit_transform(df['department'].astype(str))     # Learn mapping and transform department -> ints

# %%
# Add the encoded categorical columns to the feature list so they become part of the model inputs.
features.extend(['job_level_encoded', 'department_encoded'])  # Include categorical signals with numeric features

# %%
# Build the feature matrix X and the regression target y.
# .fillna(0): simple imputation strategy to avoid NaNs in features; consider better imputation for production.
# y is continuous burnout_risk (regression target).
X = df[features].fillna(0)   # Select features and replace NaNs with 0s
y = df['burnout_risk']       # Continuous target to predict (regression)

# %%
# Optional shape check in notebooks; in a script this computes and discards the shape tuple.
X.shape  # Useful interactively to verify dimensions

# %%
# Split data: first into train_full and test sets.
# Parameters:
# - test_size=0.2: reserve 20% for final evaluation (typical default).
# - random_state=42: makes the split reproducible; 42 is a common convention.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42  # Hold out 20% for testing; fixed seed for reproducibility
)

# Make a validation split from the training data (no stratify for regression on continuous targets).
# Parameters:
# - test_size=0.2: 20% of the training set becomes validation (~16% of overall data).
# - random_state=42: reproducible split for comparable experiments.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42  # Internal validation set from training data
)

# Scale features to stabilize optimization: fit on train only to avoid leakage, then transform val/test.
# StandardScaler: centers each feature (mean=0) and scales to unit variance (std=1).
scaler = StandardScaler()                 # No parameters: standard behavior suffices for most tabular regression
X_train = scaler.fit_transform(X_train)   # fit_transform: learn scaling params on training data, then apply
X_val = scaler.transform(X_val)           # transform: apply the same scaling to validation data
X_test = scaler.transform(X_test)         # transform: apply the same scaling to test data

# %%
# Print counts to confirm split sizes at runtime (sanity checks).
print('training samples:', len(X_train))     # Expected ~64% of original after val split
print('validation samples:', len(X_val))     # Expected ~16% of original
print('test samples:', len(X_test))          # Expected 20% of original

# %%
# Define the regression model architecture using a simple feedforward network.
model = Sequential()  # Sequential: stack layers in order for a straightforward MLP

# First hidden layer:
# - Dense(33): 33 units provide moderate capacity; tune based on validation curves.
# - input_dim=X_train.shape[1]: number of input features; required only on the first layer.
# - activation='relu': ReLU is a standard, stable nonlinearity for hidden layers.
model.add(Dense(33, input_dim=X_train.shape[1], activation='relu'))  # 33 chosen as modest width to avoid overfitting yet capture patterns

# Dropout(0.3): randomly drops 30% of units during training to reduce overfitting; 0.3 is a moderate strength.
model.add(Dropout(0.3))  # Regularization strength balances bias/variance

# Second hidden layer:
# - Dense(11): smaller layer to reduce capacity deeper into the network.
# - activation='relu': continue using ReLU for stable gradients.
model.add(Dense(11, activation='relu'))  # 11 units constrains complexity, encouraging generalization

# Dropout(0.2): slightly less aggressive dropout deeper in the network to keep representational power.
model.add(Dropout(0.2))  # Reduced dropout deeper allows some richer combinations of features

# Output layer for regression:
# - Dense(1): single continuous output for burnout_risk prediction.
# - activation='linear': identity mapping suitable for regression; avoids clipping (unlike 'relu' or 'sigmoid').
model.add(Dense(1, activation='linear'))  # Linear activation preserves continuous range

# %%
# Configure optimizer, loss, and metrics for regression.
# Optimizer:
# - Adam(learning_rate=0.001): 0.001 is the common default; works well for many tabular tasks. Lower if unstable.
optimizer = Adam(learning_rate=0.001)  # Default beta params; LR chosen for stability-speed tradeoff

# Compile the model:
# - loss='mae': Mean Absolute Error is robust to outliers and interpretable in target units.
# - metrics=[RootMeanSquaredError(name='rmse'), 'mae']: report RMSE (sensitive to larger errors) and MAE alongside loss.
model.compile(
    loss='mae',
    optimizer=optimizer,
    metrics=[RootMeanSquaredError(name='rmse'), 'mae']  # RMSE complements MAE by penalizing larger errors
)

# %%
# Callbacks to improve training stability and generalization.
# EarlyStopping:
# - monitor='val_mae': track validation MAE (align with training objective) to decide when to stop.
# - patience=10: wait up to 10 epochs without improvement before stopping (tunable).
# - restore_best_weights=True: revert to weights from the best (lowest) val_mae epoch.
early_stopping = EarlyStopping(monitor='val_mae', patience=10, restore_best_weights=True)  # Prevent overtraining on noise

# ReduceLROnPlateau:
# - monitor='val_mae': reduce LR when validation MAE plateaus.
# - factor=0.5: halve the learning rate upon plateau.
# - patience=5: wait 5 epochs without improvement before reducing LR.
# - min_lr=1e-6: do not reduce below this minimum to avoid excessively tiny steps.
# - verbose=1: print a message when LR is reduced for visibility in logs.
reduce_lr = ReduceLROnPlateau(monitor='val_mae', factor=0.5, patience=5, min_lr=1e-6, verbose=1)  # LR scheduling to escape plateaus

# %%
# Train the model with explicit validation data.
# Parameters:
# - epochs=100: upper bound on passes through the training data; EarlyStopping usually halts earlier.
# - batch_size=33: balances convergence speed and gradient noise; chosen close to a common default.
# - validation_data=(X_val, y_val): explicit, fixed validation set ensures stable metrics per epoch.
# - callbacks=[early_stopping, reduce_lr]: apply the safeguards during training.
# - verbose=1: print per-epoch progress (0 = silent, 2 = one line per epoch).
history = model.fit(
    X_train,                # Scaled training features
    y_train,                # Corresponding continuous targets
    epochs=100,             # Max epochs; early stopping controls overfitting
    batch_size=33,          # Mini-batch size; moderate to ensure stable gradients without excessive noise
    validation_data=(X_val, y_val),  # Fixed validation set for consistent metrics
    callbacks=[early_stopping, reduce_lr],  # Training control for generalization and stability
    verbose=1               # Show epoch-level training progress
)

# %%
# Evaluate on the held-out test set to estimate generalization performance.
# Returns: [loss (MAE), rmse (metric), mae (metric)]
# - verbose=0: suppress batch logs for a clean summary.
test_loss, test_rmse, test_mae = model.evaluate(X_test, y_test, verbose=0)  # Evaluate metrics on unseen test data
print(f'Test MAE (loss): {test_loss:.4f}, Test RMSE: {test_rmse:.4f}, Test MAE (metric): {test_mae:.4f}')  # Report metrics succinctly

# Additional regression metric: R² (coefficient of determination).
# - model.predict(...): get continuous predictions on test set.
# - .squeeze(): flatten to 1D for metric function compatibility.
# - r2_score(y_test, y_pred): measures variance explained (1.0 = perfect, 0.0 = mean predictor).
y_pred = model.predict(X_test, verbose=0).squeeze()  # Model predictions; squeeze to 1D vector
r2 = r2_score(y_test, y_pred)                        # Compute R² to quantify explained variance
print(f'R^2 score: {r2:.4f}')                        # Present R² alongside MAE/RMSE

# %%
# End of annotated regression script.
# Tips:
# - If underfitting: consider increasing units, reducing dropout, or training longer.
# - If overfitting: consider stronger regularization (more dropout, L2), or early stopping with smaller patience.
# - If training is unstable: try a smaller learning rate (e.g., 3e-4) or normalize the target distribution if skewed.