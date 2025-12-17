# %% [markdown]
# ### What changed
#
# 1. Stabilized inputs
#     1.1 Added StandardScaler after the train/test split so optimization isn’t dominated by large-scale features (e.g., salary).
# 2. Corrected and regularized the network
#     2.1 Only the first Dense layer defines the input dimension.
#     2.2 Added Dropout for regularization to reduce overfitting.
# 3. Safer optimization and controlled training
#     3.1 Switched to Adam with a lower learning rate (0.0007) for stability on tabular data.
#     3.2 Added EarlyStopping (restore best weights) and ReduceLROnPlateau on val_loss.
#     3.3 Capped max epochs to 100 and used a batch size of 32.
# 4. Explicit test evaluation at the end
#     4.1 Prints Test accuracy and loss after training completes.
#
# ### Why this fixes worsening accuracy
#
# 1. Feature scaling makes gradients well-conditioned which prevents divergence and reduces training instability.
# 2. Proper input shape and reduced model capacity with dropout limit overfitting.
# 3. EarlyStopping and ReduceLROnPlateau prevent the model from wandering into worse minima as epochs increase and help it converge to a stable solution.

# %%
# Imports
import pandas as pd  # DataFrame operations and CSV I/O
from sklearn.model_selection import train_test_split  # Train/test splitting with stratification support
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Categorical encoding and feature scaling
from sklearn.metrics import accuracy_score  # Optional external metric computation (Keras also reports accuracy)
from tensorflow.keras.models import Sequential, load_model  # Sequential model API; load_model for later reuse if desired
from tensorflow.keras.layers import Dense, Dropout  # Fully connected and regularization layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Training control callbacks (ES + LR scheduler)
from tensorflow.keras.optimizers import Adam  # Optimizer with adaptive learning rate (robust default)

# %%
# Load dataset from CSV.
# Reason: pandas.read_csv provides fast, convenient parsing; path is relative to working directory.
df = pd.read_csv('synthetic-employee-dataset.csv')  # Reads the entire CSV into a DataFrame in memory

# %%
# Create binary target label based on burnout_risk threshold.
# - Threshold 0.6: values > 0.6 considered high risk (label 1), else low risk (label 0).
# Reason: Converts continuous risk score into a binary classification target aligned with sigmoid/binary crossentropy.
df['high_burnout'] = df['burnout_risk'].apply(lambda x: 1 if x > 0.6 else 0)  # Thresholding into {0,1}

# %%
# Balance the dataset by taking up to 5000 rows from each class.
# - df[df['high_burnout'] == 1].iloc[:5000, :] -> up to 5000 high-risk samples
# - df[df['high_burnout'] == 0].iloc[:5000, :] -> up to 5000 low-risk samples
# Reason: Prevents class imbalance from biasing the model; the cap of 5000 limits memory/time usage.
df = pd.concat([
    df[df['high_burnout'] == 1].iloc[:5000, :],  # Positive class slice (up to 5k)
    df[df['high_burnout'] == 0].iloc[:5000, :]   # Negative class slice (up to 5k)
])

# %%
# Define input feature columns.
# Reason: Includes numeric indicators of tenure, compensation, satisfaction, workload, sentiment, overtime,
# training participation, role complexity, and career progression which are predictive of burnout.
features = [
    'tenure_months',             # Months since joining (tenure)
    'salary',                    # Compensation magnitude; large scale, hence scaling later
    'satisfaction_score',        # Self-reported satisfaction
    'workload_score',            # Workload intensity
    'team_sentiment',            # Team-level sentiment aggregate
    'overtime_hours',            # Overtime hours
    'training_participation',    # Participation in training programs
    'role_complexity_score',     # Role complexity indicator
    'career_progression_score'   # Career progression indicator
]

# %%
# Prepare label encoders for categorical features.
# Reason: LabelEncoder maps categories to integer codes (0..n-1) so they can be used as numeric inputs.
# Note: One-hot encoding is often preferred to avoid artificial ordinality, but LabelEncoder is simpler for baselines.
le_level = LabelEncoder()  # Encoder for job_level
le_dept = LabelEncoder()   # Encoder for department

# %%
# Fit encoders and transform categorical columns to integer codes.
# .astype(str): ensures a consistent representation even if original types vary.
df['job_level_encoded'] = le_level.fit_transform(df['job_level'].astype(str))      # Learn mapping and transform job_level
df['department_encoded'] = le_dept.fit_transform(df['department'].astype(str))     # Learn mapping and transform department

# %%
# Add encoded categorical columns to the feature list.
# Reason: Include department and job level signals alongside numeric indicators.
features.extend(['job_level_encoded', 'department_encoded'])  # Append encoded categoricals to the inputs

# %%
# Build feature matrix X and label vector y.
# .fillna(0): simple imputation to avoid NaNs causing errors in the model input pipeline.
X = df[features].fillna(0)   # Select input columns and replace NaNs with zeros
y = df['high_burnout']       # Binary labels {0,1}

# %%
# Split into train/test with stratification to preserve class distribution.
# Parameters:
# - test_size=0.2: 20% of data reserved for final evaluation (common practice).
# - random_state=42: reproducible split across runs.
# - stratify=y: keep class proportions consistent between train and test splits.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features to stabilize training (fit on train only to avoid leakage).
# - StandardScaler: zero mean, unit variance scaling per feature improves gradient conditioning.
# - fit_transform on training set; transform on test set with same parameters.
scaler = StandardScaler()          # Default standardization; robust first choice for tabular MLPs
X_train = scaler.fit_transform(X_train)  # Fit only on training to avoid leaking test statistics
X_test = scaler.transform(X_test)        # Apply the exact same scaling to test data

# %%
# Print sample counts for sanity check.
print('training samples:', len(X_train))  # Expect ~80% of the balanced dataset
print('test samples:', len(X_test))       # Expect ~20% of the balanced dataset

# %%
# Define a feedforward neural network for binary classification.
# Architecture rationale:
# - Dense(32, relu): first hidden layer with moderate capacity; relu for nonlinearity.
# - Dropout(0.3): regularization to reduce overfitting by randomly dropping 30% of units during training.
# - Dense(16, relu): second hidden layer with smaller capacity to further abstract features.
# - Dropout(0.2): slightly lower dropout deeper in the network to retain representational power.
# - Dense(1, sigmoid): single-unit output producing a probability of the positive class (label 1).
model = Sequential()  # Simple stack of layers, suitable for tabular classification
model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))  # input_dim = number of features; 32 balances capacity vs. overfit
model.add(Dropout(0.3))  # 0.3 chosen as a balanced regularization strength
model.add(Dense(16, activation='relu'))  # Smaller layer to limit model capacity and overfitting
model.add(Dropout(0.2))  # Slightly less dropout for deeper layer
model.add(Dense(1, activation='sigmoid'))  # Sigmoid squashes to [0,1] probability for binary target

# %%
# Compile the model with optimizer, loss, and metrics.
# - optimizer = Adam(learning_rate=0.0007): slightly lower LR than the default 0.001 to improve stability on noisy tabular data.
# - loss = 'binary_crossentropy': appropriate for binary classification with sigmoid output.
# - metrics = ['accuracy']: track classification accuracy during training/evaluation.
optimizer = Adam(learning_rate=0.0007)  # Lower LR can smooth training curves and avoid oscillations
model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])  # BCE aligns with sigmoid output

# %%
# Define training callbacks.
# EarlyStopping:
# - monitor='val_loss': use validation loss to gauge generalization.
# - patience=10: stop if no improvement for 10 epochs (tunable; balances early stop vs. undertraining).
# - restore_best_weights=True: reload the best-performing weights on stop.
# ReduceLROnPlateau:
# - monitor='val_loss': reduce LR when improvement stalls on validation loss.
# - factor=0.5: halve learning rate upon plateau to take finer steps.
# - patience=5: wait 5 epochs with no improvement before reducing LR.
# - min_lr=1e-6: floor to avoid excessively small LR (which can stall learning).
# - verbose=1: print LR reduction events for visibility in logs.
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)  # Prevents overfitting on noise
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)  # LR schedule on plateaus

# %%
# Train the model.
# Parameters:
# - epochs=100: upper bound on training passes; EarlyStopping typically halts earlier.
# - batch_size=32: common choice balancing utilization and gradient noise.
# - validation_split=0.2: use 20% of the training data internally for validation metrics (random, but fine after balancing).
#   Note: For strict reproducibility or class-stratified validation, perform an explicit val split like in the multiclass script.
# - callbacks=[early_stopping, reduce_lr]: apply the defined training controls.
# - verbose=1: print per-epoch progress logs.
history = model.fit(
    X_train,                 # Scaled training features
    y_train,                 # Binary labels {0,1}
    epochs=100,              # Max epochs; early stopping curtails if val_loss stops improving
    batch_size=32,           # Typical mini-batch size for tabular MLPs
    validation_split=0.2,    # Random 20% of training becomes validation set for monitoring
    callbacks=[early_stopping, reduce_lr],  # Apply ES and LR scheduling
    verbose=1                # Show progress per epoch
)

# %%
# Evaluate on the test set.
# - verbose=0: suppress per-batch logs for concise output.
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)  # Evaluate on held-out data
print(f'Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}')  # Final performance summary