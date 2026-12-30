# 💻 Laptop Price Predictor

🚀 **Live App:** [Try the Laptop Price Predictor](https://emara-laptop-price-predictor.streamlit.app/)

An end-to-end Machine Learning web application that predicts laptop prices in **Euros (€)** based on hardware specifications and converts the result to **Egyptian Pounds (EGP)** using a customizable exchange rate.

---

## 🛠️ Key Highlights
- **Data Cleaning & Feature Engineering:**
  - Extracted **Touchscreen**, **IPS Panel**, and calculated **PPI (Pixels Per Inch)** from screen resolution and display size.
  - Parsed dual storage configurations (`SSD` & `HDD`) and unified units into GB.
  - Categorized noisy text fields (`Cpu_Brand`, `Gpu_Brand`, `OS`) and removed rare outliers.
- **Leak-Free ML Pipeline:** Built a Scikit-Learn `Pipeline` with `ColumnTransformer` and `OneHotEncoder(handle_unknown='ignore')` to handle raw categorical inputs safely at inference time.
- **Target Transformation:** Applied log transformation (`np.log` / `np.exp`) to handle skewed laptop prices.
- **Interactive Web App:** Deployed with **Streamlit** for real-time predictions.

---

## 📊 Model Comparison

| Model | R² Score | MAE (Euros) |
| :--- | :---: | :---: |
| Random Forest Regressor | 82.00% | €187.08 |
| Gradient Boosting Regressor | 82.74% | €193.73 |
| **XGBoost Regressor (Selected)** 🏆 | **84.41%** | **€176.12** |

---

## 🧰 Tech Stack
- **Language:** Python
- **Data & ML:** Pandas, NumPy, Scikit-Learn, XGBoost, Joblib
- **Deployment:** Streamlit, Streamlit Community Cloud

---

## 📂 Project Structure
```text
├── index.py            # Data cleaning, feature engineering, model training & saving
├── app.py              # Streamlit web application
├── pipe.pkl            # Trained Scikit-Learn Pipeline (Preprocessor + XGBoost)
├── df.pkl              # Cleaned dataset for UI dropdowns & column alignment
├── laptop_price.csv    # Raw dataset
└── requirements.txt    # Exact library versions for deployment
```

---

## ▶️ Run Locally
```bash
git clone [https://github.com/Emara242/laptop-price-predictor.git](https://github.com/Emara242/laptop-price-predictor.git)
cd laptop-price-predictor
pip install -r requirements.txt
python -m streamlit run app.py
```
