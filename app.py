import streamlit as st
import numpy as np
import pickle

# ตั้งค่า page
st.set_page_config(page_title="Iris App", page_icon="🌸", layout="centered")

# โหลดโมเดล
model = pickle.load(open('iris_model.pkl', 'rb'))

# Title + Header
st.markdown(
    "<h1 style='text-align: center; color: #FF4B4B;'>🌸 Iris Prediction App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>ทำนายสายพันธุ์ดอกไม้จากค่าทางชีวภาพ</p>",
    unsafe_allow_html=True
)

st.divider()

# Sidebar
st.sidebar.header("🎛️ Input Features")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
sepal_width = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
petal_width = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Layout 2 column
col1, col2 = st.columns(2)

with col1:
    st.metric("Sepal Length", sepal_length)
    st.metric("Sepal Width", sepal_width)

with col2:
    st.metric("Petal Length", petal_length)
    st.metric("Petal Width", petal_width)

st.divider()

# Predict
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

if st.button("🔍 Predict", use_container_width=True):
    prediction = model.predict(input_data)[0]

    st.subheader("🌼 Result")

    if prediction == "setosa":
        st.success("🌱 Setosa")
    elif prediction == "versicolor":
        st.warning("🌼 Versicolor")
    else:
        st.error("🌸 Virginica")

    st.balloons()