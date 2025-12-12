🏡 Real Estate Investment Assistant

ML-powered tool to evaluate property investment suitability and forecast 5-year future price
This project uses machine learning to help users analyse real-estate properties in India.
It predicts:
Good_Investment → Is this property a good investment? (Classification)
Future_Price_5Y → What will be the estimated price after 5 years? (Regression)

The project also includes:
. Full EDA
. Feature engineering
. ML modeling (classification + regression)
. MLflow experiment tracking & model registry
. Streamlit web application
. Visual insights (heatmaps, charts, filtering)

📁 Project Structure

RealEstate_Investment_Project/
│
├── data/
│   ├── raw/
│   ├── cleaned_india_housing_prices.csv
│
├── notebooks/
│   ├── 1_EDA.ipynb
│   ├── 2_feature_engineering.ipynb
│
├── src/
│   ├── 3_modeling.py
│   ├── 4_A_mlflow_logging.py
│   ├── 4_B_mlflow_register_and_promote.py
│   ├── 5_streamlit_app.py
│
├── models/
│   ├── pipe_random_forest.pkl
│   ├── pipe_linear_regression.pkl
│   ├── pipe_random_forest_regressor.pkl
│   ├── pipe_xgb_reg.pkl (optional)
│
├── README.md
├── requirements.txt
└── mlruns/

🎯 Project Goals
Build an ML system that predicts:

1. Whether a property is a good investment
2. Estimated future price (5 years)
3. Track experiments using MLflow
4. Deploy the solution through a Streamlit app
5. Provide visual insights to help users make data-driven decisions

✨ Features
✔️ ML Models

✨Classification Target: Good_Investment
  Models used:
. Logistic Regression
. Random Forest Classifier
. XGBoost Classifier

✨Regression Target: Future_Price_5Y
  Models used:
. Linear Regression
. Random Forest Regressor
. XGBoost Regressor

✔️ MLflow Integration
1. Tracks parameters, metrics, artifacts
2. Runs stored locally under mlruns/
3. Model Registry used to register best model

✔️ Streamlit Web App
1. Interactive form for submitting property details
2. Real-time predictions:
3. Good Investment? ✓
5. Estimated 5-year price ✓

👓 Visual analytics:
. Median price per City

🏡 Top Localities
. Size vs Price hexbin
. Data filtering (BHK, Price range, City)

📊 Evaluation Metrics
Classification
. Accuracy
. Precision
. Recall
. F1 Score
. ROC AUC

Regression
. RMSE
. MAE
. R² Score

🚀 How to Run the Project
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Run MLflow UI (optional)
mlflow ui
Open browser → http://127.0.0.1:5000

3️⃣ Train models
python src/3_modeling.py

4️⃣ Log models with MLflow
python src/4_A_mlflow_logging.py

5️⃣ Register & promote best model
python src/4_B_mlflow_register_and_promote.py

6️⃣ Launch Streamlit app
streamlit run src/5_streamlit_app.py

📈 Results (Example)
. Best classifier: Random Forest (AUC ~0.96+)
. Best regressor: XGBoost / Random Forest (R² > 0.99)

Streamlit app gives predictions instantly using saved pipelines

🛠️ Technologies Used
. Python
. Pandas / NumPy
. Scikit-Learn
. XGBoost
. MLflow
. Streamlit
. Matplotlib / Seaborn

🧠 Key Learnings
. Building ML pipelines with preprocessing
. Using MLflow to track experiments
. Saving & loading ML models
. Creating a functional ML app with Streamlit
. Data visualization and real-estate insights
. Deployment-ready architecture

📌 Future Improvements
. Add SHAP feature importance
. Add map-based visualisation (Folium)
. Add multi-city comparison dashboard
. Connect Streamlit app to a database

👩‍💻 Author
Khatri Nilofer Aejaz
Data Science & Machine Learning Enthusiast