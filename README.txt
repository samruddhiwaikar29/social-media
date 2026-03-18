================================================================
  SOCIAL MEDIA ADDICTION PREDICTOR
  ML Project — Random Forest + Flask Backend
================================================================

FOLDER STRUCTURE:
-----------------
social_media_addiction/
│
├── Student_Social_Media_Addiction.csv   ← PUT YOUR CSV HERE
├── train_model.py                       ← Run this FIRST
├── app.py                               ← Run this SECOND
├── requirements.txt                     ← Python packages needed
├── README.txt                           ← You are reading this
│
├── templates/
│   └── index.html                       ← Frontend (auto-served by Flask)
│
└── static/                              ← (empty — for future CSS/images)


================================================================
STEP-BY-STEP SETUP (Follow in order, no steps can be skipped)
================================================================

─────────────────────────────────────────
STEP 1: Make sure Python is installed
─────────────────────────────────────────
Open Command Prompt (Windows) or Terminal (Mac/Linux) and type:

    python --version

You should see Python 3.9 or higher.
If not, download from: https://www.python.org/downloads/


─────────────────────────────────────────
STEP 2: Place the CSV file in the folder
─────────────────────────────────────────
Copy your dataset file:
    Student_Social_Media_Addiction.csv

into the same folder as train_model.py and app.py.

The folder should now look like:
    social_media_addiction/
        Student_Social_Media_Addiction.csv   ← here
        train_model.py
        app.py
        ...


─────────────────────────────────────────
STEP 3: Open terminal IN this folder
─────────────────────────────────────────
Windows:
  - Open the folder in File Explorer
  - Click the address bar, type "cmd", press Enter

Mac/Linux:
  - Right-click the folder → "Open Terminal here"
  OR
  - cd path/to/social_media_addiction


─────────────────────────────────────────
STEP 4: Install required Python packages
─────────────────────────────────────────
Run this command:

    pip install -r requirements.txt

Wait for it to finish (may take 1-2 minutes).

If pip is not found, try:
    python -m pip install -r requirements.txt


─────────────────────────────────────────
STEP 5: Train the model and save it
─────────────────────────────────────────
Run this command:

    python train_model.py

You will see output like:
    [OK] Dataset loaded: 705 rows, 13 columns
    [OK] Training complete!
    MODEL ACCURACY: 99.29%
    [SAVED] model.pkl
    [SAVED] feature_names.pkl
    [SAVED] training_categories.pkl
    [DONE] Now run: python app.py

Three new files will appear in the folder:
    model.pkl                ← the trained Random Forest
    feature_names.pkl        ← column names used in training
    training_categories.pkl  ← category values for encoding


─────────────────────────────────────────
STEP 6: Start the Flask server
─────────────────────────────────────────
Run this command:

    python app.py

You will see:
    [OK] Model loaded (131 features)
    Open in browser: http://127.0.0.1:5000
    Press CTRL+C to stop

Keep this terminal window OPEN. Do not close it.


─────────────────────────────────────────
STEP 7: Open in browser
─────────────────────────────────────────
Open any browser (Chrome, Firefox, Edge) and go to:

    http://127.0.0.1:5000

You will see the prediction form.
Fill in the details and click "Predict" — the real ML model
will respond with the prediction and probability.


================================================================
HOW IT WORKS (The full connection explained)
================================================================

Browser (index.html)
     │
     │  User fills form and clicks "Predict"
     │
     ▼
JavaScript fetch('/predict', { method: 'POST', body: formData })
     │
     │  Sends JSON to Flask server on port 5000
     │
     ▼
Flask app.py → /predict route
     │
     │  Receives JSON
     │  Encodes input (same as training: get_dummies)
     │  Calls model.predict() and model.predict_proba()
     │
     ▼
Random Forest model (loaded from model.pkl)
     │
     │  Returns prediction (0 or 1) and probability (0.0–1.0)
     │
     ▼
Flask sends JSON response back to browser
     │
     ▼
JavaScript displays result, probability bars, and factors


================================================================
COMMON ERRORS AND FIXES
================================================================

ERROR: "python is not recognized"
FIX:   Use "python3" instead of "python"
       OR reinstall Python and check "Add to PATH"

ERROR: "No module named flask"
FIX:   Run: pip install -r requirements.txt

ERROR: "[ERROR] model.pkl not found"
FIX:   You skipped Step 5. Run: python train_model.py first

ERROR: "[ERROR] File not found: Student_Social_Media_Addiction.csv"
FIX:   Place the CSV in the same folder as train_model.py

ERROR: "Address already in use" (port 5000)
FIX:   Change port in app.py: app.run(debug=True, port=5001)
       Then open: http://127.0.0.1:5001

ERROR: Page loads but prediction shows error box
FIX:   Make sure app.py is still running in the terminal


================================================================
TO STOP THE SERVER
================================================================
Press CTRL + C in the terminal where app.py is running.


================================================================
FILES GENERATED AFTER TRAINING
================================================================
model.pkl               — Trained Random Forest model (~5MB)
feature_names.pkl       — List of 131 feature column names
training_categories.pkl — Unique values per categorical column
                          (used to encode new predictions correctly)

================================================================
