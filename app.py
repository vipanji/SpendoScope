from flask import Flask, request, jsonify
from joblib import load # Tool for loading the saved model and preprocessing tools
import pandas as pd
import numpy as np

# --- 1. Load Pretrained Components ---

# Load the trained model, scaler, and encoder
try:
    model = load('overspending_model.joblib')
    scaler = load('scaler.joblib')
    encoder = load('category_encoder.joblib')
except FileNotFoundError:
    # This is a critical error; the model must be trained first by running model_builder.py
    print("ERROR: Run 'modelbuilder.py' first to train and save the model files.")
    exit()

# Initialize the Flask application
app = Flask(__name__)

# --- 2. Define the Prediction Endpoint ---

@app.route('/predict_overspending', methods=['POST'])
def predict():
    """
    Handles POST requests to predict overspending based on JSON input.
    Input example: {"income": 50000, "spend": 40000, "category": "shopping"}
    """
    # Get JSON data from the request
    data = request.get_json(force=True)

    # Validate required fields
    required_keys = ['income', 'spend', 'category']
    if not all(k in data for k in required_keys):
        return jsonify({"error": "Missing required fields: income, spend, category"}), 400

    # Create a DataFrame from the single input
    input_df = pd.DataFrame([data])

    # --- 3. Preprocessing the Input ---

    # 3a. Encode the categorical feature
    # Ensure the input category is in a list for the encoder, and handle unknown categories
    try:
        # Transform the 'category' using the loaded LabelEncoder
        category_encoded = encoder.transform(input_df['category'].str.title())
        input_df['category_encoded'] = category_encoded
    except ValueError:
        # If the category is new (not seen in training data), assign a safe default/handle error
        return jsonify({"error": f"Unknown category: {data['category']}"}), 400

    # 3b. Scale the numerical features ('income', 'spend')
    # Use the loaded StandardScaler to scale the new data point
    numerical_features = input_df[['income', 'spend']]
    scaled_features = scaler.transform(numerical_features)
    input_df['income'] = scaled_features[:, 0]
    input_df['spend'] = scaled_features[:, 1]

    # Select the features in the order the model expects
    final_input = input_df[['income', 'spend', 'category_encoded']]

    # --- 4. Model Prediction ---

    # Get the prediction probability
    # model.predict_proba returns [[Prob_Not_Overspending, Prob_Overspending]]
    prediction_proba = model.predict_proba(final_input)[0, 1]

    # Model prediction works internally:
    # If the predicted probability of "Overspending" (class 1) is > 0.5,
    # the model predicts Overspending; otherwise, it predicts Normal Spending.
    OVERSPEND_PROB_THRESHOLD = 0.5
    if prediction_proba >= OVERSPEND_PROB_THRESHOLD:
        prediction_label = "Overspending"
    else:
        prediction_label = "Normal Spending"

    # --- 5. Return Response ---

    # Return the prediction as a JSON object
    return jsonify({
        "prediction": prediction_label,
        "probability_overspending": f"{prediction_proba:.2f}"
    })

# Run the application
if __name__ == '__main__':
    # Ensure you run model_builder.py first!
    # To run the API: python app.py
    # To test locally: curl -X POST http://127.0.0.1:5000/predict_overspending -H "Content-Type: application/json" -d '{"income": 50000, "spend": 40000, "category": "shopping"}'
    app.run(debug=True)