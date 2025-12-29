import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt

st.title("Insurance Cost Predictor")

# Load model
with open("insurance_model.pkl", "rb") as file:
    regressor = pickle.load(file)

st.success("Model loaded successfully!")

age = st.number_input("Age", 0, 100, 30)
sex = st.selectbox("Sex", ["Male", "Female"])
bmi = st.number_input("BMI", 0.0, 60.0, 25.0)
children = st.number_input("Children", 0, 10, 0)
smoker = st.selectbox("Smoker", ["Yes", "No"])
region = st.selectbox("Region", ["Southeast","Southwest","Northeast","Northwest"])

# Encoding
sex = 1 if sex == "Female" else 0
smoker = 1 if smoker == "No" else 0
region_dict = {"Southeast":0,"Southwest":1,"Northeast":2,"Northwest":3}
region = region_dict[region]

if st.button("Predict"):
    input_data = np.array([age, sex, bmi, children, smoker, region]).reshape(1, -1)
    prediction = regressor.predict(input_data)
    st.success(f"Insurance Cost: USD {prediction[0]:.2f}")


# Load errors
with open("errors.pkl", "rb") as f:
    train_error, test_error = pickle.load(f)

st.subheader("Model Error Analysis")

fig, ax = plt.subplots()

ax.scatter(range(len(train_error)), train_error, label="Training Error")
ax.scatter(range(len(test_error)), test_error, label="Testing Error")

ax.axhline(0)
ax.set_xlabel("Data Points")
ax.set_ylabel("Error (Actual - Predicted)")
ax.legend()

st.pyplot(fig)


if st.checkbox("Show Error Distribution"):
    plt.hist(train_error, bins=30, alpha=0.7)
    st.pyplot(plt)
