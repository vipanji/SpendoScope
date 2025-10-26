import streamlit as st
import pandas as pd
import numpy as np
from joblib import load # Used to load the saved model and preprocessing tools

# --- 1. Configuration and Model Loading ---

# Set up the page layout
st.set_page_config(
    page_title="Financial Health Dashboard",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Define the path to the saved files (ensure model_builder.py has been run!)
MODEL_PATH = 'overspending_model.joblib'
SCALER_PATH = 'scaler.joblib'
ENCODER_PATH = 'category_encoder.joblib'

@st.cache_resource # Cache resource helps load the model only once
def load_all_artifacts():
    """Loads the trained ML model, scaler, and encoder."""
    try:
        model = load(MODEL_PATH)
        scaler = load(SCALER_PATH)
        encoder = load(ENCODER_PATH)
        return model, scaler, encoder
    except FileNotFoundError:
        st.error("Model files not found. Please run 'python model_builder.py' first.")
        return None, None, None

# Load the model and preprocessing tools
model, scaler, encoder = load_all_artifacts()

# Define categories (must match those used in model_builder.py)
CATEGORIES = ['Groceries', 'Shopping', 'Utilities', 'Rent', 'Travel', 'Entertainment']

# --- 2. Prediction Function ---

def make_prediction(income, spend, category):
    """
    Preprocesses the raw input and calls the ML model for prediction.
    """
    if model is None:
        return None, None
        
    # 2a. Prepare data in the expected DataFrame structure
    input_data = pd.DataFrame({
        'income': [income],
        'spend': [spend],
        'category': [category]
    })

    # 2b. Encode the categorical feature
    try:
        # The encoder expects the category string
        category_encoded = encoder.transform(input_data['category'])
        input_data['category_encoded'] = category_encoded
    except ValueError:
        st.warning(f"Category '{category}' is unknown to the model. Using default.")
        # Handle unknown categories gracefully (e.g., use a default encoded value)
        input_data['category_encoded'] = 0 
    
    # 2c. Scale the numerical features
    # Select the columns used for scaling
    numerical_features = input_data[['income', 'spend']].copy()
    
    # Transform the numerical data using the loaded scaler
    scaled_features = scaler.transform(numerical_features)
    
    # Reassemble the final features in the order the model was trained on
    final_input = pd.DataFrame({
        'income': scaled_features[:, 0], # Scaled income
        'spend': scaled_features[:, 1],  # Scaled spend
        'category_encoded': input_data['category_encoded']
    })
    
    # 2d. Get prediction probability
    # model.predict_proba returns [[Prob_Not_Overspending, Prob_Overspending]]
    prediction_proba = model.predict_proba(final_input)[0, 1]

    # Convert probability to final label (Overspending if probability > 0.5)
    prediction_label = "Overspending" if prediction_proba >= 0.5 else "Normal Spending"
    
    return prediction_label, prediction_proba

# --- 3. Streamlit UI Layout ---

st.title("AI Personal Finance Predictor 🧠")
st.markdown("---")

st.header("Enter Financial Data")

# Input widgets
col1, col2 = st.columns(2)

with col1:
    income = st.number_input(
        "Annual Income ($)",
        min_value=1000,
        value=60000,
        step=1000,
        format="%d",
        help="Your total yearly income."
    )

with col2:
    spend = st.number_input(
        "Annual Spending ($)",
        min_value=0,
        value=35000,
        step=500,
        format="%d",
        help="Your total yearly spending."
    )

category = st.selectbox(
    "Main Spending Category",
    options=CATEGORIES,
    index=1, # Default to Shopping, a high-impact category
    help="Select the category representing your dominant spending habit."
)

# Prediction button
if st.button("Analyze Spending", use_container_width=True, type="primary"):
    # Check if inputs are reasonable
    if income <= spend and (income > 0 or spend > 0):
        st.warning("Warning: Your spending seems to exceed your income or is very high. The model will analyze this scenario.")
        
    # Call the prediction function
    prediction, probability = make_prediction(income, spend, category)

    if prediction is not None:
        # Display results container
        st.markdown("## Analysis Result")
        
        # Color the background based on the prediction
        if prediction == "Overspending":
            color = "bg-red-100 border-red-500"
            text_color = "text-red-700"
        else:
            color = "bg-green-100 border-green-500"
            text_color = "text-green-700"

        # Display the result in a styled block
        st.markdown(
            f"""
            <div style="padding: 20px; border-radius: 10px; border: 2px solid; {color}; text-align: center;">
                <p class='text-lg font-semibold {text_color}'>Prediction Status:</p>
                <h3 class='text-5xl font-extrabold {text_color} mb-2'>{prediction}</h3>
                <p class='text-md text-gray-600'>Confidence: {(probability * 100):.1f}%</p>
            </div>
            """, 
            unsafe_allow_html=True
        )

# Footer for running instructions
st.markdown("---")
st.caption("Powered by Logistic Regression (Trained in `model_builder.py`)")
