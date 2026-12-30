import streamlit as st
import joblib
import numpy as np
import pandas as pd

# تحميل الموديل والبيانات المحفوظة
pipe = joblib.load('pipe.pkl')
df = joblib.load('df.pkl')

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻")
st.title("💻 توقّع سعر اللابتوب (Laptop Price Predictor)")
st.write("اختار مواصفات اللابتوب واضغط على زرار التوقّع عشان تعرف السعر التقريبي باليورو.")

# تقسيم الواجهة لعمودين بشكل منظم
col1, col2 = st.columns(2)

with col1:
    company = st.selectbox('الشركة (Brand)', sorted(df['Company'].unique()))
    laptop_type = st.selectbox('نوع الجهاز (Type)', sorted(df['TypeName'].unique()))
    ram = st.selectbox('الرامات (RAM - GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
    weight = st.number_input('الوزن بالكيلو (Weight - kg)', min_value=0.5, max_value=5.0, value=1.8, step=0.1)
    touchscreen = st.selectbox('شاشة لمس (Touchscreen)', ['No', 'Yes'])
    ips = st.selectbox('شاشة IPS', ['No', 'Yes'])

with col2:
    screen_size = st.number_input('مقاس الشاشة بالبوصة (Inches)', min_value=10.0, max_value=18.5, value=15.6, step=0.1)
    resolution = st.selectbox('دقة الشاشة (Resolution)', [
        '1920x1080', '1366x768', '1600x900', '3840x2160',
        '3200x1800', '2880x1800', '2560x1600', '2560x1440', '2304x1440'
    ])
    cpu = st.selectbox('المعالج (CPU)', sorted(df['Cpu_Brand'].unique()))
    gpu = st.selectbox('كارت الشاشة (GPU)', sorted(df['Gpu_Brand'].unique()))
    os = st.selectbox('نظام التشغيل (OS)', sorted(df['OS'].unique()))
    ssd = st.selectbox('مساحة SSD (GB)', [0, 128, 256, 512, 1024, 2048], index=3)
    hdd = st.selectbox('مساحة HDD (GB)', [0, 128, 256, 512, 1024, 2048], index=0)
eur_to_egp = st.number_input('سعر اليورو بالمصري (EGP)', min_value=1.0, value=55.0, step=0.5)

# زرار التوقّع
if st.button('توقّع السعر 🔍', use_container_width=True):
    # تحويل Yes/No إلى 1 و 0
    touch_val = 1 if touchscreen == 'Yes' else 0
    ips_val = 1 if ips == 'Yes' else 0

    # حساب الـ PPI بنفس معادلة index.py
    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size

    # تجميع المدخلات في DataFrame بنفس أسماء وترتيب أعمدة التدريب
    query = pd.DataFrame([{
        'Company': company,
        'TypeName': laptop_type,
        'Ram': ram,
        'Weight': weight,
        'Touchscreen': touch_val,
        'Ips': ips_val,
        'PPI': ppi,
        'Cpu_Brand': cpu,
        'Gpu_Brand': gpu,
        'OS': os,
        'SSD': ssd,
        'HDD': hdd
    }])
    query = query[df.drop(columns=['Price_euros']).columns]
    predicted_eur = int(np.exp(pipe.predict(query)[0]))
    predicted_egp = int(predicted_eur * eur_to_egp)
    st.success(f"💰 السعر المتوقّع: **€{predicted_eur:,}** (حوالي **{predicted_egp:,} جنيه مصري**)")
