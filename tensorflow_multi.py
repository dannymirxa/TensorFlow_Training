# %% [markdown]
# ### What changed
#
# 1. Stabilized inputs
#     1.1 Added StandardScaler after the train/test split so optimization isn’t dominated by large-scale features (e.g., salary).
# 2. Corrected and regularized the network
#     2.1 Only the first Dense layer defines the input dimension.
#     2.2 Added Dropout for regularization to reduce overfitting.
# 3. Safer optimization and controlled training
#     3.1 Switched to Adam with a lower learning rate (0.001 in code; reduce further if unstable).
#     3.2 Added EarlyStopping (restore best weights) and ReduceLROnPlateau on val_loss.
#     3.3 Reduced max epochs to 100 and used a batch size of 32.
# 4. Explicit test evaluation at the end
#     4.1 Prints Test accuracy and loss after training completes.
#
# ### Why this fixes worsening accuracy
#
# 1. Feature scaling makes gradients well-conditioned which prevents divergence and reduces training instability.
# 2. Proper input shape and reduced model capacity with dropout limit overfitting.
# 3. EarlyStopping and ReduceLROnPlateau prevent the model from wandering into worse minima as epochs increase and help it converge to a stable solution.

# %%
# Import core libraries for data handling, preprocessing, modeling, and training control.
import pandas as pd  # DataFrame operations, CSV I/O; pd is the conventional alias
from sklearn.model_selection import train_test_split  # Split utility for creating train/val/test sets
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Encode categorical features; scale numeric features for stable optimization
from sklearn.metrics import accuracy_score  # Optional external metric computation (Keras also reports accuracy)
from tensorflow.keras.models import Sequential, load_model  # Sequential model API for stacking layers; load_model for potential reuse
from tensorflow.keras.layers import Dense, Dropout  # Dense (fully connected) and Dropout (regularization) layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Training control callbacks for early stop and LR scheduling
from tensorflow.keras.optimizers import Adam  # Optimizer with adaptive learning rate (good default baseline)

# %%
# Read the synthetic dataset from disk.
# Reason: pandas provides fast CSV parsing; path is relative to the working directory.
df = pd.read_csv('synthetic-employee-dataset.csv')  # Loads dataset into memory as a DataFrame

# %%
# Define a function to map a continuous burnout_risk into three discrete classes 0,1,2.
# Thresholds:
# - x >= 0.6 -> class 2 (highest risk)
# - 0.3 <= x < 0.6 -> class 1 (medium risk)
# - else -> class 0 (low risk)
# Reason: Keras expects integer class indices in [0, num_classes-1] for sparse_categorical_crossentropy.
def classify(x):
    # Map to 0,1,2 for Keras (0..num_classes-1)
    if x >= 0.6:         # Choose 0.6 as upper threshold to isolate highest-risk population (more conservative)
        return 2
    elif x >= 0.3 and x < 0.6:  # Mid-band between 0.3 and 0.6 forms the medium-risk class
        return 1
    else:
        return 0  # Values below 0.3 are considered low risk (baseline group)

# %%
# Create the target column 'high_burnout' by applying the classification function to the continuous score.
# Reason: Converts regression-like label into categorical classes usable by a classifier.
df['high_burnout'] = df['burnout_risk'].apply(lambda x: classify(x))  # Vectorized apply to create integer class labels

# %%
# Balance classes 0,1,2 robustly to the smallest class count (capped at 4000).
# min_count: ensures equal representation per class, capped to avoid excessive sample size.
# groupby/apply(sample): per-class random sampling for balance; random_state=42 ensures reproducibility.
min_count = int(min(df['high_burnout'].value_counts().min(), 4000))  # Cap keeps memory/time manageable while balancing
df = df.groupby('high_burnout', group_keys=False).apply(
    lambda x: x.sample(n=min_count, random_state=42)  # Sample equal counts per class to avoid class imbalance bias
)

# %%
# Select numeric and encoded categorical features for the model input.
# Reason:
# - Numeric features capture continuous signals (tenure, salary, survey scores).
# - Encoded categorical features (added later) capture department/job-level signals.
features = [
    'tenure_months',             # Tenure (months); time in company
    'salary',                    # Compensation magnitude; scaled later so it doesn't dominate gradients
    'satisfaction_score',        # Employee satisfaction measure
    'workload_score',            # Workload intensity proxy
    'team_sentiment',            # Aggregated sentiment from team
    'overtime_hours',            # Overtime effort
    'training_participation',    # Training participation indicator
    'role_complexity_score',     # Complexity of role responsibilities
    'career_progression_score'   # Perceived/observed career progression
]

# %%
# Instantiate label encoders for categorical columns.
# Reason: LabelEncoder maps categories to integers (0..n-1) for model consumption.
# Note: One-hot encoding is often preferred; LabelEncoder is simpler but injects ordinality.
le_level = LabelEncoder()  # Encoder for job_level
le_dept = LabelEncoder()   # Encoder for department

# %%
# Fit encoders and transform categorical columns to integer codes.
# .astype(str): ensures consistent string representation; avoids issues with mixed types.
df['job_level_encoded'] = le_level.fit_transform(df['job_level'].astype(str))     # Learn categories and map to ints
df['department_encoded'] = le_dept.fit_transform(df['department'].astype(str))    # Ditto for department

# %%
# Extend the feature list with the newly encoded categorical features.
features.extend(['job_level_encoded', 'department_encoded'])  # Append encoded categoricals to numeric inputs

# %%
# Build the feature matrix X and label vector y.
# .fillna(0): replaces missing numeric values with 0 to avoid NaNs in model input.
# Reason: Simplest imputation; consider more robust strategies (median) in production.
X = df[features].fillna(0)  # Select columns and impute missing values
y = df['high_burnout']      # Integer classes {0,1,2}; suitable for sparse categorical loss

# %%
# Split into train/test with stratification to preserve class proportions.
# Parameters:
# - test_size=0.2: 20% for final holdout evaluation (standard practice).
# - random_state=42: reproducibility of the split.
# - stratify=y: ensures each class proportion is preserved in train/test.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # Stratified split maintains class balance across splits
)

# Make a stratified validation split from the training set.
# Parameters:
# - test_size=0.2: 20% of training set becomes validation (i.e., 16% of total).
# - random_state=42: reproducible split.
# - stratify=y_train_full: preserves class distribution in validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

# Scale features to stabilize training (fit on train only to avoid leakage).
# Reason: StandardScaler zero-centers and unit-scales features; improves gradient conditioning.
# - fit_transform on X_train: learn scaling parameters from train.
# - transform on X_val/X_test: apply the same scaling to val/test.
scaler = StandardScaler()   # No special params; default standardization is sufficient
X_train = scaler.fit_transform(X_train)  # Fit scaler on train to avoid leaking validation/test distribution
X_val = scaler.transform(X_val)          # Apply learned scaling to validation
X_test = scaler.transform(X_test)        # Apply learned scaling to test

# %%
# Print sample counts to confirm split sizes and class balance.
print('training samples:', len(X_train))      # Sanity check
print('validation samples:', len(X_val))      # Sanity check
print('test samples:', len(X_test))           # Sanity check

# %%
# Define a simple feedforward neural network for multiclass classification.
# Layer choices:
# - Dense(32, relu): initial hidden layer with 32 units; relu for nonlinearity and stable gradients.
# - Dropout(0.3): regularization to reduce overfitting; 30% of units dropped during training.
# - Dense(16, relu): smaller hidden layer for feature abstraction.
# - Dropout(0.2): lighter regularization deeper in the network.
# - Dense(3, softmax): 3 output units for the three classes; softmax normalizes to probabilities.
model = Sequential()  # Sequential container to stack layers in order
model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))  # input_dim: number of features; 32 balances capacity vs overfitting
model.add(Dropout(0.3))  # 0.3 chosen as moderate regularization; tune based on validation
model.add(Dense(16, activation='relu'))  # Smaller layer to limit capacity and overfitting
model.add(Dropout(0.2))  # Slightly lower dropout deeper in the network
model.add(Dense(3, activation='softmax'))  # Output units = number of classes (3); softmax for probabilities

# %%
# Configure optimizer and loss.
# Optimizer:
# - Adam(learning_rate=0.001): widely used default LR; balances convergence speed and stability.
# Loss:
# - sparse_categorical_crossentropy: expects integer class labels (0..C-1), avoids one-hot encoding.
# Metrics:
# - 'accuracy': straightforward classification performance indicator.
optimizer = Adam(learning_rate=0.001)  # Default Adam LR; lower to 7e-4 if training appears unstable
model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])  # Accuracy is intuitive for multiclass

# %%
# Define callbacks to improve generalization and training stability.
# EarlyStopping:
# - monitor='val_loss': track validation loss as a proxy for generalization.
# - patience=10: allow up to 10 epochs without improvement before stopping.
# - restore_best_weights=True: revert to the best epoch's weights after stopping.
# ReduceLROnPlateau:
# - monitor='val_loss': reduce LR when validation loss plateaus.
# - factor=0.5: halve the LR upon plateau.
# - patience=5: wait 5 epochs of no improvement before reducing LR.
# - min_lr=1e-6: prevent LR from getting too small.
# - verbose=1: log LR reductions to the console.
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)  # Helps avoid overfitting
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)  # LR scheduling for plateaus

# %%
# Train the model.
# Parameters:
# - epochs=100: maximum number of passes over the data; EarlyStopping usually stops earlier.
# - batch_size=32: common mini-batch size; balances gradient noise and performance.
# - validation_data=(X_val, y_val): explicit validation set for reliable metrics.
# - callbacks=[...]: apply EarlyStopping and LR scheduling.
# - verbose=1: show per-epoch training logs.
history = model.fit(
    X_train,                  # Feature matrix (scaled)
    y_train,                  # Integer class labels per sample
    epochs=100,               # Cap on epochs; early stop halts earlier if val_loss stops improving
    batch_size=32,            # Typical batch size for tabular data
    validation_data=(X_val, y_val),  # Explicit validation set to monitor generalization
    callbacks=[early_stopping, reduce_lr],  # Apply training controls
    verbose=1                 # Detailed logs per epoch
)

# %%
# Evaluate on the holdout test set to estimate generalization.
# Parameters:
# - verbose=0: suppress per-batch logs during evaluation for clean output.
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)  # Compute loss and accuracy on unseen data
print(f'Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}')  # Final report

# %%
# End of script.
# Notes:
# - Consider one-hot encoding for categorical features in future iterations.
# - Consider class weights instead of balancing if you want to reflect natural prevalence.
# - Fix a global random seed (numpy/tensorflow) for full reproducibility across runs if needed.