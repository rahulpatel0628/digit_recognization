import streamlit as st
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from io import BytesIO

st.title("Handwritten Digit Analyze")
 
#load jupyter model
def load_model():
    return joblib.load("digit_recognition_pipeline.joblib")

model = load_model()

#upload digits
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image (28×28 recommended)",
    type=None
)



#prediction

if uploaded_file is not None:

    file_bytes = uploaded_file.read()
    
    img = Image.open(BytesIO(file_bytes)).convert("L")


    img = img.resize((28, 28))

   
    img_array = 255 - np.array(img)

    
    img_array = img_array.astype(np.float32)
    img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
    img_array = (img_array * 255).astype(np.uint8)

   
    img_array = img_array.reshape(1, -1)


    df_input = pd.DataFrame(
        img_array,
        columns=[f"pixel_{i}" for i in range(784)]
    )

    prediction = model.predict(df_input)[0]

   
    st.image(img, caption="Uploaded Digit", width=150)
    st.success(f"Predicted Digit: **{prediction}**")