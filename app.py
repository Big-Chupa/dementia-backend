from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

# Initialize the API app (Very similar to const app = express() in Node)
app = FastAPI(title="Dementia Detection API", version="1.0")

# Enable CORS so your React frontend can communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, change this to your actual React app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the Champion Model and Scaler that we saved earlier
try:
    model = joblib.load('champion_rf_model.pkl')
    scaler = joblib.load('oasis_scaler.pkl')
    print("Model and Scaler loaded successfully!")
except Exception as e:
    print(f"Error loading files: {e}")

# Define the expected input data schema (Similar to a Mongoose Schema)
class PatientData(BaseModel):
    Age: float
    EDUC: float
    SES: float
    MMSE: float
    eTIV: float
    nWBV: float
    ASF: float
    Gender: str  # Expected 'M' or 'F'

# Create the POST route (Similar to app.post('/predict', ...) in Express)
@app.post("/predict")
def predict_dementia(data: PatientData):
    try:
        # 1. Handle Categorical Data (The 'M/F' column)
        # During training, pd.get_dummies converted 'M' to 1 and 'F' to 0 (drop_first=True)
        is_male = 1 if data.Gender.upper() == 'M' else 0

        # 2. Reconstruct the exact DataFrame structure the scaler expects
        input_df = pd.DataFrame({
            'Age': [data.Age],
            'EDUC': [data.EDUC],
            'SES': [data.SES],
            'MMSE': [data.MMSE],
            'eTIV': [data.eTIV],
            'nWBV': [data.nWBV],
            'ASF': [data.ASF],
            'M/F_M': [is_male]  # This must match the exact dummy column name from training
        })

        # 3. Scale the input data
        scaled_input = scaler.transform(input_df)

        # 4. Make the prediction
        prediction = model.predict(scaled_input)[0]
        # Get the confidence percentage (probability)
        probability = model.predict_proba(scaled_input)[0][1]

        # 5. Format the JSON response
        result = "High Risk of Dementia" if prediction == 1 else "Low Risk / Healthy"
        
        return {
            "status": "success",
            "prediction_code": int(prediction),
            "diagnosis": result,
            "confidence_score": round(float(probability * 100), 2)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# A simple root route to verify the server is running
@app.get("/")
def read_root():
    return {"message": "Dementia Detection API is up and running!"}
