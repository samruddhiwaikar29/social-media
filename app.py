# ============================================================
# app.py
# Flask backend — serves the HTML page and handles predictions
# RUN AFTER train_model.py
#
# Usage:
#   python app.py
#   Then open: http://127.0.0.1:5000
# ============================================================

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ── Load saved model artifacts ───────────────────────────────
print("\n[..] Loading model artifacts...")

if not os.path.exists('model.pkl'):
    print("[ERROR] model.pkl not found!")
    print("        Please run:  python train_model.py  first.")
    exit(1)

model             = joblib.load('model.pkl')
feature_names     = joblib.load('feature_names.pkl')
training_categories = joblib.load('training_categories.pkl')

print(f"[OK] Model loaded  ({len(feature_names)} features)")
print(f"[OK] Training categories loaded")


# ── Helper: build encoded row from form data ─────────────────
def encode_input(form_data):
    """
    Takes raw form values (same as the CSV columns),
    applies the same get_dummies encoding used during training,
    and returns a DataFrame with exactly the same columns
    as the training feature set.
    """

    # Build a single-row dict from form input
    raw = {
        'Age':                           int(form_data['age']),
        'Gender':                        form_data['gender'],
        'Academic_Level':                form_data['academic_level'],
        'Country':                       form_data['country'],
        'Avg_Daily_Usage_Hours':         float(form_data['avg_daily_usage_hours']),
        'Most_Used_Platform':            form_data['most_used_platform'],
        'Affects_Academic_Performance':  form_data['affects_academic_performance'],
        'Sleep_Hours_Per_Night':         float(form_data['sleep_hours_per_night']),
        'Mental_Health_Score':           int(form_data['mental_health_score']),
        'Relationship_Status':           form_data['relationship_status'],
        'Conflicts_Over_Social_Media':   int(form_data['conflicts_over_social_media']),
    }

    # Create DataFrame with the input row
    input_df = pd.DataFrame([raw])

    # Get dummies — but we must match exactly what training produced
    # Strategy: create a DataFrame that contains ALL training category values,
    # append our input row, encode, then keep only our row
    full_rows = []

    for col in ['Gender', 'Academic_Level', 'Country', 'Most_Used_Platform',
                'Affects_Academic_Performance', 'Relationship_Status']:
        for val in training_categories[col]:
            dummy_row = {k: np.nan for k in raw.keys()}
            dummy_row[col] = val
            full_rows.append(dummy_row)

    dummy_df = pd.DataFrame(full_rows)
    combined = pd.concat([input_df, dummy_df], ignore_index=True)

    # Encode
    combined_encoded = pd.get_dummies(combined, drop_first=True)

    # Take only the first row (our actual input)
    input_encoded = combined_encoded.iloc[[0]]

    # Align columns to exactly match training feature names
    # Missing columns → 0, Extra columns → dropped
    input_aligned = input_encoded.reindex(columns=feature_names, fill_value=0)

    return input_aligned


# ── Routes ────────────────────────────────────────────────────

@app.route('/')
def home():
    """Serve the main prediction page"""
    # Pass unique country list to template for dropdown
    countries = sorted(training_categories.get('Country', []))
    platforms = sorted(training_categories.get('Most_Used_Platform', []))
    return render_template('index.html', countries=countries, platforms=platforms)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives JSON from the HTML form via fetch(),
    runs the real Random Forest model,
    returns prediction + probability as JSON.
    """
    try:
        form_data = request.get_json()

        # Encode input the same way training data was encoded
        input_encoded = encode_input(form_data)

        # Predict
        prediction    = int(model.predict(input_encoded)[0])
        probabilities = model.predict_proba(input_encoded)[0]

        prob_not_addicted = round(float(probabilities[0]) * 100, 2)
        prob_addicted     = round(float(probabilities[1]) * 100, 2)

        # Feature contributions (top 5 for explanation)
        fi = pd.Series(model.feature_importances_, index=feature_names)
        top_features = fi.sort_values(ascending=False).head(5).index.tolist()

        response = {
            'success':           True,
            'prediction':        prediction,
            'label':             'Addicted' if prediction == 1 else 'Not Addicted',
            'prob_addicted':     prob_addicted,
            'prob_not_addicted': prob_not_addicted,
            'risk_score':        prob_addicted,
            'top_features':      top_features,
            'input_summary': {
                'usage_hours':   form_data['avg_daily_usage_hours'],
                'sleep_hours':   form_data['sleep_hours_per_night'],
                'mental_health': form_data['mental_health_score'],
                'conflicts':     form_data['conflicts_over_social_media'],
                'academic_impact': form_data['affects_academic_performance'],
            }
        }

        print(f"[PREDICT] {form_data.get('age')}yr {form_data.get('gender')} → "
              f"{'ADDICTED' if prediction==1 else 'NOT ADDICTED'} "
              f"({prob_addicted}%)")

        return jsonify(response)

    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model_loaded': True, 'features': len(feature_names)})


# ── Run ───────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  Social Media Addiction Predictor — Flask Server")
    print("="*55)
    print("\n  Open in browser:  http://127.0.0.1:5000")
    print("  Press CTRL+C to stop\n")
    app.run(debug=True, port=5000)
