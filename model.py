import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

 
def generate_data_ad():
    np.random.seed(42)
    n_samples=200

    google_ads=np.random.randint(100, 1000,n_samples)
    fb_ads=np.random.randint(100, 1000, n_samples)

    newspaper=np.random.randint(10,100,n_samples)
    flyers=np.random.randint(10,50,n_samples)
    radio=np.random.randint(50,200,n_samples)

    revenue=(google_ads*2.5)+(fb_ads*1.8)+np.random.normal(0,50,n_samples)

    df = pd.DataFrame({
            'Google_Ads': google_ads,
            'Facebook_Ads': fb_ads,
            'Newspaper': newspaper,
            'Flyers': flyers,
            'Radio': radio,
            'Revenue': revenue
    })

    return df

def train_model(df, alpha_val):
    X = df.drop('Revenue', axis=1)
    y = df[ 'Revenue']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    lasso = Lasso(alpha=alpha_val)
    lasso.fit(X_train, y_train)
    
    ridge = Ridge(alpha=alpha_val)
    ridge.fit(X_train, y_train)

    return lasso, ridge, X_test, y_test, X.columns


def train_all_models(df, alpha_val):
    """
    Train all 6 ML models and return them along with evaluation metrics.
    Returns:
        models       – dict of {name: fitted_model}
        metrics_df   – DataFrame with Accuracy(R²%), MAE, RMSE, R² for each model
        X_test, y_test – held-out test data
        features     – list of feature column names
    """
    X = df.drop('Revenue', axis=1)
    y = df['Revenue']
    features = list(X.columns)
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
 
    model_definitions = {
        "Linear Regression":    LinearRegression(),
        "Ridge Regression":     Ridge(alpha=alpha_val),
        "Lasso Regression":     Lasso(alpha=alpha_val),
        "Random Forest":        RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost":              XGBRegressor(
                                    n_estimators=100,
                                    learning_rate=0.1,
                                    random_state=42,
                                    verbosity=0
                                ),
        "Decision Tree":        DecisionTreeRegressor(random_state=42),
    }
 
    models = {}
    records = []
 
    for name, model in model_definitions.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
 
        r2   = r2_score(y_test, y_pred)
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        acc  = max(r2 * 100, 0)          # Accuracy expressed as R² × 100 (clamped ≥ 0)
 
        models[name] = model
        records.append({
            "Model":        name,
            "Accuracy (%)": round(acc,  2),
            "MAE":          round(mae,  4),
            "RMSE":         round(rmse, 4),
            "R² Score":     round(r2,   4),
        })
 
    metrics_df = pd.DataFrame(records).sort_values("R² Score", ascending=False).reset_index(drop=True)
 
    return models, metrics_df, X_test, y_test, features