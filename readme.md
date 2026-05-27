# Predictive Advertisement Budget Optimizer with AI Marketing Strategy Agent

## Full Project Description

This project is a machine learning and artificial intelligence web application built using Python, Streamlit, Scikit-learn, XGBoost, and the Google Gemini 2.5 Flash API. It is designed to solve a real-world digital marketing problem: helping businesses and marketing managers predict revenue from advertising spend across multiple channels and make smarter, data-driven budget allocation decisions through an interactive, browser-based dashboard.

---

## Problem Statement

Marketing teams spend significant budgets across multiple advertising channels such as Google Ads, Facebook Ads, Newspaper, Radio, and Flyers without always knowing which channels genuinely drive revenue and which are wasteful. Traditional spreadsheet-based analysis cannot quantify channel-level contribution, simulate what-if budget scenarios, or provide intelligent strategy recommendations in real time. This project addresses all three gaps in a single unified tool.

---

## What the Application Does

The application is divided into six interactive tabs within a Streamlit dashboard.

1. Dashboard Tab: Displays key performance indicators (KPIs) including the best-performing ad channel, weakest channel, number of active features identified by Lasso Regression, and the current regularization strength (Alpha).

2. Revenue Simulator Tab: Allows users to enter custom advertising budgets for each channel (Google Ads, Facebook Ads, Newspaper, Flyers, Radio), select from preset marketing scenarios (Conservative, Aggressive, Social Media Focus, or Custom), and run an instant revenue prediction using any of the six trained ML models. It also calculates Return on Investment (ROI) and estimated profit, and triggers the Gemini AI agent to generate a full marketing strategy report.

3. Model Analysis Tab: Displays the Lasso and Ridge regression coefficient tables, showing exactly how much each advertising channel contributes to revenue. Demonstrates the feature elimination behavior of Lasso Regression where channels with zero coefficient are automatically identified as non-contributing.

4. Model Comparison Tab: Benchmarks all six machine learning models side by side using four evaluation metrics: Accuracy (R2 x 100), Mean Absolute Error (MAE), Root Mean Square Error (RMSE), and R2 Score. Results are visualized as bar charts and a radar/spider chart with the best model highlighted.

5. Visualizations Tab: Shows feature importance charts for all models (coefficients for linear models, feature importances for tree-based models), a grouped bar chart comparing all models across channels, and Actual vs Predicted scatter plots to visualize prediction accuracy.

6. AI Insights Tab: Displays the best model recommendation, full model ranking table with color-coded accuracy grades, and channel-level investment advice derived from Lasso coefficients (positive channels to invest in vs. zero-coefficient channels to reduce).

---

## Machine Learning Pipeline

Synthetic Dataset Generation: A 200-sample advertising dataset is programmatically generated using NumPy with controlled randomness (seed=42). Revenue is modeled as a weighted linear combination of Google Ads (x2.5) and Facebook Ads (x1.8) spend plus Gaussian noise, intentionally excluding Newspaper, Flyers, and Radio from contributing to revenue. This tests whether ML models can discover the true signal-to-noise relationship on their own.

Train-Test Split: An 80/20 split is applied consistently across all models using Scikit-learn's train_test_split with random_state=42 for reproducibility.

Six ML Models Trained and Evaluated:
1. Linear Regression: Baseline ordinary least squares regression
2. Ridge Regression (L2 Regularization): Shrinks all coefficients, prevents overfitting
3. Lasso Regression (L1 Regularization): Performs automatic feature selection by driving irrelevant channel coefficients to exactly zero
4. Random Forest Regressor: Ensemble of 100 decision trees, captures non-linear relationships
5. XGBoost Regressor: Gradient boosted trees with strong performance on tabular data
6. Decision Tree Regressor: Interpretable single-tree model

Evaluation Metrics: Each model is scored on R2 Score, Accuracy (%), Mean Absolute Error (MAE), and Root Mean Square Error (RMSE). Results are auto-sorted by R2 Score and the best model is identified throughout the application.

Regularization Alpha Control: A real-time sidebar slider allows users to adjust the regularization strength for Ridge and Lasso models from 0.1 to 20.0. The entire app including models, metrics, and charts updates instantly as Alpha changes, demonstrating overfitting, underfitting, and feature elimination live.

---

## AI Agent Integration

The project integrates a Google Gemini 2.5 Flash large language model (LLM) as a marketing strategy agent. After the ML model predicts revenue, the agent receives the predicted revenue, calculated ROI, best-performing channel, and worst-performing channel as structured inputs via prompt engineering. It then generates a professional, structured marketing report covering budget optimization suggestions, marketing strategy improvements, risk warnings, and business insights and recommendations.

This combination of predictive ML output with generative AI recommendations bridges the gap between raw numbers and actionable business decisions.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| Web Framework | Streamlit |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| AI / LLM Integration | Google Generative AI (Gemini 2.5 Flash) |
| UI Design | Custom CSS via Streamlit markdown injection, 60-30-10 color design rule |
| Development Environment | Virtual Environment (venv) |

---

## Key Features

- Real-time interactive revenue prediction simulator
- Six-model ML benchmarking with automatic best-model selection
- Lasso-based automatic feature selection and channel importance ranking
- Live Alpha (regularization strength) slider with instant full-app retraining
- AI-generated marketing strategy using Google Gemini 2.5 Flash LLM
- ROI and profit calculation from budget inputs
- Feature importance visualization for both linear and tree-based models
- Actual vs Predicted scatter plots for all six models
- Radar chart for multi-metric model comparison
- Professional custom-themed UI with 60-30-10 color palette

---

## Keywords

machine learning, predictive analytics, advertisement budget optimization, revenue prediction, marketing ROI, Lasso regression, Ridge regression, Linear regression, Random Forest, XGBoost, Decision Tree, Scikit-learn, Streamlit, Python, AI marketing strategy, Gemini API, LLM integration, generative AI, feature selection, regularization, L1 regularization, L2 regularization, feature importance, data visualization, matplotlib, pandas, NumPy, synthetic data generation, supervised learning, regression, multi-model benchmarking, R2 score, MAE, RMSE, digital marketing analytics, ad spend optimization, budget allocation, marketing intelligence, business intelligence, interactive dashboard, data science project, AI-powered web application, prompt engineering, Google Generative AI

---

## Use Cases

- Marketing managers allocating ad budgets across channels
- Students and researchers demonstrating ML model comparison techniques
- Data science educators explaining Lasso feature elimination
- Businesses evaluating digital vs. traditional advertising ROI
- Developers learning Streamlit, ML, and LLM integration in a single project

---

## Project Files

predictive-ad-budget-optimizer/

app.py              - Main Streamlit application (all 6 tabs, UI, simulator, AI integration)
model.py            - ML pipeline (data generation, model training, evaluation metrics)
agent.py            - Gemini 2.5 Flash AI agent (prompt engineering, strategy generation)
requirements.txt    - All dependencies for reproducible environment setup
