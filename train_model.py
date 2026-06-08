import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

print("Starting Data Preprocessing...")

# 1. Load the Dataset
# This reads the CSV file into a pandas DataFrame (think of it like a virtual spreadsheet)
df = pd.read_csv('oasis_longitudinal.csv')

# 2. Clean the Data (Remove irrelevant columns and prevent data leakage)
# We drop IDs, 'Hand' (they are all right-handed), and 'CDR' (which is the actual dementia rating score, keeping it would be cheating for the model!)
columns_to_drop = ['Subject ID', 'MRI ID', 'Hand', 'Visit', 'MR Delay', 'CDR']
df = df.drop(columns=columns_to_drop)

# 3. Create our Target Variable (Demented vs. Non-Demented)
# We map 'Nondemented' to 0. We map both 'Demented' and 'Converted' (patients who later developed dementia) to 1.
df['Group'] = df['Group'].replace({'Nondemented': 0, 'Demented': 1, 'Converted': 1}).astype(int)

# Separate the features (X) from the target/answer (y)
X = df.drop(columns=['Group'])
y = df['Group'].astype(int)

# 4. Handle Missing Values (Median Imputation as per your proposal)
# OASIS data often has missing values in SES (Socioeconomic Status) and MMSE (Mental State Exam).
imputer = SimpleImputer(strategy='median')
# We temporarily grab numerical columns to fill their missing gaps
numeric_cols = ['Age', 'EDUC', 'SES', 'MMSE', 'eTIV', 'nWBV', 'ASF']
X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

# 5. Categorical Encoding (One-Hot Encoding)
# The computer doesn't understand "M" or "F" for gender, so we convert it to 0s and 1s.
X = pd.get_dummies(X, columns=['M/F'], drop_first=True)

# 6. Feature Scaling
# This ensures features with large numbers (like eTIV) don't overpower small decimals (like ASF).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Handling Class Imbalance with SMOTE
# There are usually more healthy patients than demented ones. SMOTE creates synthetic data for the minority class so the model isn't biased.
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

print("Preprocessing Complete!")
print(f"Original dataset shape: {X.shape}")
print(f"Balanced dataset shape (after SMOTE): {X_balanced.shape}")
print("Class counts after balancing:\n", y_balanced.value_counts())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n--- Starting Phase 3 & 4: Model Training and Evaluation ---")

# 1. Split the data (70% Training, 30% Testing as strictly outlined in your methodology)
X_train, X_test, y_train, y_test = train_test_split(X_balanced, y_balanced, test_size=0.3, random_state=42)

# 2. Initialize the 5 Models
# We set random_state=42 so you get the exact same reproducible results every time you run it
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine": SVC(probability=True, random_state=42),
    "Linear Regression": LinearRegression()
}

# 3. Train and Evaluate
results = []

for name, model in models.items():
    # Train the "brain"
    model.fit(X_train, y_train)
    
    # Make predictions on the hidden 30% test data
    if name == "Linear Regression":
        # Note: Linear Regression outputs decimals (like 0.7 or 0.2). 
        # Since we need binary (1 or 0), we threshold it at 0.5. If it's above 0.5, we classify as Demented (1).
        y_pred_continuous = model.predict(X_test)
        y_pred = [1 if val >= 0.5 else 0 for val in y_pred_continuous]
    else:
        y_pred = model.predict(X_test)
    
    # Calculate the crucial medical metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Save the scores
    results.append({
        "Algorithm": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })

# 4. Display the Comparative Analysis
results_df = pd.DataFrame(results)
print("\nFinal Model Performance Comparison:")
print("-" * 65)
print(results_df.to_string(index=False))
print("-" * 65)

import joblib

print("\n--- Starting Phase 5: Saving the Champion Model ---")

# 1. Isolate the winning model (Random Forest)
champion_model = models["Random Forest"]

# 2. Save the model to a file
joblib.dump(champion_model, 'champion_rf_model.pkl')

# 3. Save the scaler (Crucial for processing future data!)
joblib.dump(scaler, 'oasis_scaler.pkl')

print("Success! 'champion_rf_model.pkl' and 'oasis_scaler.pkl' have been saved to your project folder.")
