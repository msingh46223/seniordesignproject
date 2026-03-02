import streamlit as st
import pydicom
import numpy as np
from PIL import Image
import dicom_preview
import NN
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
anyready = False
pcaready = False

st.title("User Interface")
st.write(
    "Click the button to import your files. Make sure you are uploading files cropped to focus on the aneurysm, and that the mask is correct."
)

uploaded_any_mask = st.file_uploader("Upload the aneurysm mask", type = "tif", max_upload_size=1000)
if uploaded_any_mask:
    anyready = True
uploaded_pca_mask = st.file_uploader("Upload the PCA mask",type = "tif", max_upload_size=1000)
if uploaded_pca_mask:
    pcaready = True

if anyready & pcaready:
    st.write("Files uploaded!")
    prob = 5 #init probability


    st.image(uploaded_any_mask)

    #st.write("Select Raymond-Roy classification:")
    stage = st.radio("**Raymond-Roy class:**",[1,2,3])
#    st.radio("Pick one", ["cats", "dogs"])

    match stage:
        case 1:
            prob += 2
        case 2:
            prob += 24
        case 3:
            prob += 39
    
    age = st.number_input("**Patient Age:**", 0, 125)
    if age > 25:
        prob += ((age-25)//2)

    sex = st.radio("**Patient Sex:**", ["Female","Male","Unknown"])
    match sex:
        case "Female":
            prob -= 5
        case "Male":
            prob += 5

    smoker = st.radio("**Patient Smoking Status:**", ["Nonsmoker","Smoker","Quit smoking within last 6 months"])
    match smoker:
        case "Nonsmoker":
            prob -= int(prob * .48)
        case "Smoker":
            prob = prob
        case "Quit smoking within last 6 months":
            prob -= int(prob * .23)

    probability = NN.run_inference(uploaded_any_mask,uploaded_pca_mask)
    print("probability is ", probability)
    if probability == 1:
        st.write("Recurrence is predicted")
    else:
        st.write("Recurrence is not predicted")

    csv_contents = f'''Raymond-Roy Class, Patient Age, Patient Sex, Smoking Status, Recurrence Prediction,
    {stage}, {age}, {sex}, {smoker}, {probability}
    '''

    st.download_button(
    label="Download CSV of patient data",
    data=csv_contents,
    file_name="data.csv",
    mime="text/csv",
    )