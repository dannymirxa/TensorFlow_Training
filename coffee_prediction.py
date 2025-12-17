import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def load_and_prepare():
    """Load, clean, aggregate, and feature-engineer the coffee sales data."""
    # Load
    df1 = pd.read_csv('data/index_1.csv')
    df2 = pd.read_csv('data/index_2.csv')
    df = pd.concat([df1, df2], ignore_index=True)

    # Drop columns safely (present in some files)
    df = df.drop(columns=['card', 'datetime'], errors='ignore')

    # Parse date robustly
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])

    # Sort and aggregate by date and categories
    df = df.sort_values('date')
    df = df.groupby(['date', 'cash_type', 'coffee_name'], as_index=False)['money'].sum()

    # Group-wise lag features (avoid leakage across categories)
    df = df.sort_values(['coffee_name', 'cash_type', 'date'])
    df['money_lag1'] = df.groupby(['coffee_name', 'cash_type'])['money'].shift(1)
    df['money_lag2'] = df.groupby(['coffee_name', 'cash_type'])['money'].shift(2)

    # Calendar features (useful seasonality signals)
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # Set index for plotting convenience
    df = df.set_index('date')

    # One-hot encode categorical variables
    df = pd.get_dummies(df, columns=['coffee_name', 'cash_type'], drop_first=True)

    # Remove rows with NaNs introduced by lagging
    df = df.dropna()

    return df


def time_series_split(X, y, test_size=0.2):
    """Strict time-based split: train on the first (1 - test_size), test on the last test_size."""
    split_idx = int(len(X) * (1 - test_size))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test


def evaluate_and_plot(y_test, y_pred, X_test):
    """Print metrics and plot actual vs predicted series. Includes a naive baseline for reference."""
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R^2: {r2:.4f}")

    # Naive baseline using lag1
    if 'money_lag1' in X_test.columns:
        baseline_pred = X_test['money_lag1'].values
        mae_b = mean_absolute_error(y_test, baseline_pred)
        rmse_b = np.sqrt(mean_squared_error(y_test, baseline_pred))
        r2_b = r2_score(y_test, baseline_pred)
        print(f"Baseline (lag1) -> MAE: {mae_b:.2f}, RMSE: {rmse_b:.2f}, R^2: {r2_b:.4f}")

    plt.figure(figsize=(12, 6))
    plt.plot(y_test.index, y_test, label='Actual', color='green')
    plt.plot(y_test.index, y_pred, label='Predicted', color='black')
    plt.title('Time Series Regression: Coffee Money')
    plt.xlabel('Date')
    plt.ylabel('Money')
    plt.legend()
    plt.tight_layout()
    plt.show()








def main():
    # 1) Load and prepare the data
    df = load_and_prepare()

    # 2) Separate features (X) and target (y)
    X = df.drop(columns='money')
    y = df['money']

    # 3) Keep the time order: train on earlier dates, test on recent dates
    X_train, X_test, y_train, y_test = time_series_split(X, y, test_size=0.2)

    # 4) Fit a simple Linear Regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5) Predict on the test set
    y_pred = model.predict(X_test)

    # 6) Peek at the first few actual vs predicted values
    comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}, index=y_test.index)
    print(comparison.head())

    # 7) Evaluate and visualize results
    evaluate_and_plot(y_test, y_pred, X_test)


if __name__ == "__main__":
    main()
