
import streamlit as st
import numpy as np
import pandas as pd
import joblib

#First lets load the instances that were created
with open('sc.joblib','rb') as file:
    scale=joblib.load(file)
with open('pca1.joblib','rb') as file:
    pca=joblib.load(file)
with open('final_model.joblib','rb') as file:
    model=joblib.load(file)

def prediction(input_list):
    scaled_input=scale.transform([input_list])
    pca_input=pca.transform(scaled_input)
    output=model.predict(pca_input)[0]
    if output==0:
        return 'Developing'
    elif output==1:
        return 'Developed'
    else:
        return 'Underdeveloped'

def main():
    st.title('Help NGO Foundation')
    st.subheader('This application will give the status of a country based on socio-economic and Health factors')
    
    gdp=st.text_input('enter the GDP per population of a country')
    inc=st.text_input('enter the per capita income of a country')
    imp=st.text_input('enter the imports in terms of % of gdp')
    exp=st.text_input('enter the exports in terms of % of gdp')
    inf=st.text_input('enter the infation rate in a country(%)')
    
    hel=st.text_input('enter the expenditure on health in terms % of gdp')
    ch_n=st.text_input('enter the number of deaths per 1000 births for <5years old')
    fer=st.text_input('enter the average children born to each woman in a country')
    lf=st.text_input('enter the average life expectancy of a country')
    
    in_data=[ch_n,exp,hel,imp,inc,inf,lf,fer,gdp]
    if st.button('Predict'):
        response=prediction(in_data)
        st.success(response)

if __name__=='__main__':
    main()
