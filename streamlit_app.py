
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('linear_regression_model.pkl')

st.title('Salary Prediction App')
st.write('Enter the years of experience to predict the salary.')

# Input for YearsExperience
years_experience = st.slider('Years of Experience', min_value=0.0, max_value=20.0, value=5.0, step=0.1)

# Make prediction
if st.button('Predict Salary'):
    # Create a DataFrame for prediction (model expects 2D input)
    input_df = pd.DataFrame({'YearsExperience': [years_experience]})
    predicted_salary = model.predict(input_df)[0]
    st.success(f'Predicted Salary: ${predicted_salary:,.2f}')
