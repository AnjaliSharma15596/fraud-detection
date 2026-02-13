import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

# Load your dataset
df = pd.read_csv("creditcard_balanced_2500.csv")

# Select the 12 features you want to use
selected_features = ['V2', 'V3', 'V4', 'V7', 'V8', 'V10', 'V11', 'V12', 'V13', 'V14', 'V16', 'V17']
X = df[selected_features]

# Initialize and fit the scaler on the full dataset (only selected features)
scaler = StandardScaler()
scaler.fit(X)

# Save the scaler to a file
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Scaler fitted and saved successfully.")


# Load the trained model and scaler
with open("fraud_model.pkl", "rb") as f:
    model = pickle.load(f)


st.title("Credit Card Fraud Detection")

st.header("Enter Transaction Details:")




# Input fields for the 12 selected features
feature_names = ['V2', 'V3', 'V4', 'V7', 'V8', 'V10', 'V11', 'V12', 'V13', 'V14', 'V16', 'V17']

input_features = []

for feature in feature_names:
    val = st.number_input(f"{feature}", step=0.01)
    input_features.append(val)

# Convert input features to numpy array with shape (1, 12)
input_array = np.array(input_features).reshape(1, -1)

# Debug print to verify shape
st.write(f"Shape of input array: {input_array.shape}")

if st.button("Predict"):
    try:
        # Scale input features
        input_scaled = scaler.transform(input_array)
        st.write(f"Shape after scaling: {input_scaled.shape}")

        # Predict
        prediction = model.predict(input_scaled)[0]

        # Show result
        if prediction == 1:
            st.error("Alert! This transaction is **FRAUD** 🚨")
        else:
            st.success("This transaction is **Legitimate** ✅")
    except Exception as e:
        st.error(f"Error during prediction: {e}")


