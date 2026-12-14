import numpy as np
import joblib 
import streamlit as st

#load the trained scaled model 
sc_model = joblib.load("scaled_model.pkl")
scale = joblib.load("scaler1.pkl")

#streamlit app designing

#streamlit(st) title

st.title("MACHINE LEARNING MODEL DEPLOYMENT")
# Discription
st.write("Enter your medical details to know about your diabetic status ")
 
 # define the input details 
preg = st.sidebar.number_input("preg", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
plas = st.sidebar.number_input("plas", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
pres = st.sidebar.number_input("pres", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
skin = st.sidebar.number_input("skin", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
test = st.sidebar.number_input("test", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
mass = st.sidebar.number_input("mass", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
pedi = st.sidebar.number_input("pedi", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)
age = st.sidebar.number_input("age", min_value = 0.0, max_value=100.0,value = 50.0, step=0.1)

#model processing
input_data = np.array([[preg,plas,pres,skin,test,mass,pedi,age]])
# standared scaling scaler_1pkl
scaled_input_data = scale.transform(input_data)

#placing buttopn for predicting option, for prediction  by entered values
if st.sidebar.button("Predict"):
    results = sc_model.predict(scaled_input_data)
    if results[0] ==0:
        st.success(f"YOU ARE NOT DIABETIC. prediction:  {results[0]}")
    else:
        st.success(f"YOU ARE DIABETIC. prediction:  {results[0]}")
            
