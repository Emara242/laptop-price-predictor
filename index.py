import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

# ==========================================
# 1. تحميل البيانات وتنظيفها (EDA & Cleaning)
# ==========================================
df = pd.read_csv('laptop_price.csv', encoding='latin-1')
df = df.drop(columns=['laptop_ID'])

df['Ram'] = df['Ram'].str.replace('GB', '').astype('int32')
df['Weight'] = df['Weight'].str.replace('kg', '').astype('float32')

# ==========================================
# 2. هندسة الخصائص (Feature Engineering)
# ==========================================
# الشاشة والـ PPI
df['Touchscreen'] = df['ScreenResolution'].str.contains('Touchscreen').astype(int)
df['Ips'] = df['ScreenResolution'].str.contains('IPS').astype(int)
res = df['ScreenResolution'].str.extract(r'(\d+)x(\d+)').astype(int)
df['X_res'] = res[0]
df['Y_res'] = res[1]
df['PPI'] = (((df['X_res']**2) + (df['Y_res']**2))**0.5 / df['Inches']).astype('float32')
df = df.drop(columns=['ScreenResolution', 'Inches', 'X_res', 'Y_res'])

# المعالج وكارت الشاشة
def get_cpu_brand(text):
    if 'Intel Core i7' in text:
        return 'Intel Core i7'
    elif 'Intel Core i5' in text:
        return 'Intel Core i5'
    elif 'Intel Core i3' in text:
        return 'Intel Core i3'
    elif 'Intel' in text:
        return 'Other Intel'
    elif 'AMD' in text:
        return 'AMD'
    else:
        return 'Other'

df['Cpu_Brand'] = df['Cpu'].apply(get_cpu_brand)
df['Gpu_Brand'] = df['Gpu'].str.split().str[0]
df = df.drop(columns=['Cpu', 'Gpu'])
df = df[df['Gpu_Brand'] != 'ARM']

# نظام التشغيل
def get_os(text):
    if 'Windows' in text:
        return 'Windows'
    elif 'Mac' in text or 'macOS' in text:
        return 'Mac'
    else:
        return 'Other/Linux'

df['OS'] = df['OpSys'].apply(get_os)

# مساحة التخزين (SSD & HDD)
def get_storage(text, target):
    total = 0
    for part in text.split('+'):
        if target in part:
            num_str = part.split()[0]
            if 'TB' in num_str:
                total += int(float(num_str.replace('TB', '')) * 1000)
            elif 'GB' in num_str:
                total += int(float(num_str.replace('GB', '')))
    return total

df['SSD'] = df['Memory'].apply(lambda x: get_storage(x, 'SSD'))
df['HDD'] = df['Memory'].apply(lambda x: get_storage(x, 'HDD'))
df = df.drop(columns=['OpSys', 'Memory', 'Product'])

# ==========================================
# 3. التقسيم (Train / Test Split)
# ==========================================
X = df.drop(columns=['Price_euros'])
y = np.log(df['Price_euros'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_test_real = np.exp(y_test)

# الأعمدة النصية اللي هتتحول جوه الـ ColumnTransformer
cat_cols = ['Company', 'TypeName', 'Cpu_Brand', 'Gpu_Brand', 'OS']

# ==========================================
# 4. بناء الـ Pipeline ومقارنة الموديلات
# ==========================================
models = {
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
}

for name, model in models.items():
    step1 = ColumnTransformer(transformers=[
        ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols)
    ], remainder='passthrough')

    pipe = Pipeline([
        ('step1', step1),
        ('step2', model)
    ])

    pipe.fit(X_train, y_train)
    y_pred_real = np.exp(pipe.predict(X_test))

    print(f"\n--- {name} ---")
    print(f"R2 Score: {r2_score(y_test_real, y_pred_real):.2%}")
    print(f"MAE: {mean_absolute_error(y_test_real, y_pred_real):.2f} Euros")

import joblib

# آخر موديل اتدرّب في الـ loop هو XGBoost، بنحفظه هو والجدول
joblib.dump(df, 'df.pkl')
joblib.dump(pipe, 'pipe.pkl')
print("\n✅ تم حفظ pipe.pkl و df.pkl بنجاح!")