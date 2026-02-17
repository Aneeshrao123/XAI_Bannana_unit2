import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import dice_ml
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

# Create plots directory
plot_dir = 'plots'
os.makedirs(plot_dir, exist_ok=True)

# 1. Load California Housing dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
feature_names = data.feature_names

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train the model (XGBoost Regressor)
model = xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Metrics
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"Model Performance: RMSE = {rmse:.4f}, R2 = {r2:.4f}")

# 3. Perform SHAP Analysis
print("Generating SHAP plots...")
explainer = shap.Explainer(model)
shap_values = explainer(X_test)

# Global importance (bar)
plt.figure()
shap.plots.bar(shap_values, show=False)
plt.savefig(os.path.join(plot_dir, 'shap_bar.png'), bbox_inches='tight')
plt.close()

# Summary Plot
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(os.path.join(plot_dir, 'shap_summary.png'), bbox_inches='tight')
plt.close()

# Local Explanation (Waterfall)
plt.figure()
shap.plots.waterfall(shap_values[0], show=False)
plt.savefig(os.path.join(plot_dir, 'shap_waterfall.png'), bbox_inches='tight')
plt.close()

# 4. Generate Counterfactual Explanations with DiCE
print("Generating DiCE counterfactuals...")
d = dice_ml.Data(dataframe=pd.concat([X_train, pd.Series(y_train, name='target')], axis=1), 
                continuous_features=feature_names, 
                outcome_name='target')
m = dice_ml.Model(model=model, backend="sklearn", model_type='regressor')
exp = dice_ml.Dice(d, m)

# Instance for counterfactual analysis
query_instance = X_test.iloc[0:1]
current_pred = model.predict(query_instance)[0]
print(f"Current prediction for instance 0: {current_pred:.4f}")

# a) Increase/Decrease protected house price
# Target: increase by 0.5 (scaled unit)
dice_exp_increase = exp.generate_counterfactuals(query_instance, total_CFs=1, 
                                                desired_range=[current_pred + 0.3, current_pred + 1.0])
print("\nCounterfactual to INCREASE price:")
cf_df_inc = dice_exp_increase.cf_examples_list[0].final_cfs_df
print(cf_df_inc)
cf_df_inc.to_csv(os.path.join(plot_dir, 'cf_increase.csv'), index=False)

# 4. Experimental What-If Studies
print("\nPerforming What-If Studies...")

# a) Actionable Counterfactual (Allow change only in income and house age)
dice_exp_actionable = exp.generate_counterfactuals(query_instance, total_CFs=1, 
                                                  desired_range=[current_pred + 0.3, current_pred + 1.0],
                                                  features_to_vary=['MedInc', 'HouseAge'])
print("\nActionable Counterfactual (Income and House Age only):")
cf_df_actionable = dice_exp_actionable.cf_examples_list[0].final_cfs_df
print(cf_df_actionable)
cf_df_actionable.to_csv(os.path.join(plot_dir, 'cf_actionable.csv'), index=False)

# b) Realistic Constraint Counterfactual (Fix latitude and longitude)
dice_exp_realistic = exp.generate_counterfactuals(query_instance, total_CFs=1, 
                                                 desired_range=[current_pred + 0.3, current_pred + 1.0],
                                                 features_to_vary=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup'])
print("\nRealistic Constraint Counterfactual (Fixed Latitude and Longitude):")
cf_df_realistic = dice_exp_realistic.cf_examples_list[0].final_cfs_df
print(cf_df_realistic)
cf_df_realistic.to_csv(os.path.join(plot_dir, 'cf_realistic.csv'), index=False)

# Summary for item 1: SHAP importance vs DiCE change
print("\n--- SHAP vs DiCE Comparison ---")
print(f"SHAP values for instance 0: {shap_values.values[0]}")
print(f"Features: {feature_names}")
