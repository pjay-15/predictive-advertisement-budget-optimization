# How to Run — Predictive Advertisement Budget Optimizer

## Prerequisites

Before you begin, make sure you have the following installed on your system:

- Python 3.10 or higher (https://www.python.org/downloads/)
- pip (comes bundled with Python)
- Git (https://git-scm.com/)
- A valid Google Gemini API key (https://aistudio.google.com/app/apikey)

---

## Step 1: Clone the Repository

Open your terminal (Command Prompt or PowerShell on Windows, Terminal on Mac/Linux) and run:

    git clone https://github.com/[username]/predictive-ad-budget-optimization
    cd predictive-ad-budget-optimization

---

## Step 2: Create a Virtual Environment

Creating a virtual environment keeps all project dependencies isolated from your system Python.

Windows:

    python -m venv venv
    venv\Scripts\activate

Mac / Linux:

    python -m venv venv
    source venv/bin/activate

You will see (venv) appear at the start of your terminal line. This means the environment is active.

---

## Step 3: Install Dependencies

With the virtual environment active, install all required packages using the requirements.txt file:

    pip install -r requirements.txt

This will install the following packages automatically:
- streamlit (web dashboard framework)
- scikit-learn (machine learning models)
- xgboost (XGBoost regression model)
- pandas (data handling)
- numpy (numerical computations)
- matplotlib (charts and visualizations)
- google-generativeai (Gemini AI agent)

---

## Step 4: Set Up the Gemini API Key

This project uses the Google Gemini 2.5 Flash API for the AI marketing strategy feature. You need a valid API key for this to work.

1. Go to https://aistudio.google.com/app/apikey and generate a free API key.
2. Open the file agent.py in any text editor.
3. Find this line near the top:

       genai.configure(api_key="YOUR_API_KEY_HERE")

4. Replace YOUR_API_KEY_HERE with your actual API key and save the file.

Note: Without a valid API key, all other features of the app (ML models, charts, simulator) will still work. Only the AI strategy generation in the Simulator tab will not function.

---

## Step 5: Run the Application

    streamlit run app.py

---

## Step 6: Open in Your Browser

After running the command above, Streamlit will automatically open the app in your default browser. If it does not open automatically, go to:

    http://localhost:8501

---

## What Happens on First Launch

When the app starts, it will automatically:

1. Generate a 200-sample synthetic advertising dataset
2. Train all six machine learning models (Linear Regression, Ridge, Lasso, Random Forest, XGBoost, Decision Tree)
3. Evaluate each model on Accuracy, MAE, RMSE, and R2 Score
4. Render the full interactive dashboard with all six tabs ready to use

No manual data loading or database setup is required.

---

## Project File Structure

    predictive-ad-budget-optimizer/
    |
    |-- app.py              Main Streamlit application (dashboard, tabs, UI, simulator)
    |-- model.py            ML pipeline (data generation, training, evaluation)
    |-- agent.py            Gemini AI agent (prompt engineering, strategy generation)
    |-- requirements.txt    All Python dependencies
    |-- README.md           Project documentation

---

## Common Errors and Fixes

Problem: ModuleNotFoundError for any package
Fix: Make sure your virtual environment is active and run pip install -r requirements.txt again.

Problem: streamlit is not recognized as a command
Fix: Make sure the virtual environment is active. You should see (venv) in your terminal.

Problem: Gemini API error or strategy not generating
Fix: Check that your API key in agent.py is correct and has not expired. You can generate a new one at https://aistudio.google.com/app/apikey

Problem: Port 8501 already in use
Fix: Run streamlit run app.py --server.port 8502 to use a different port.

---

## Stopping the Application

To stop the app, press Ctrl + C in your terminal.
To deactivate the virtual environment after stopping:

    deactivate
