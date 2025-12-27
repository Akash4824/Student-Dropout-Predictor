import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

# Create directories for artifacts if they don't exist
os.makedirs('model_artifacts', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

def train_and_analyze(data_path='data/student_data.csv'):
    print(f"Loading data from {data_path}...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("Data file not found. Generating new synthetic data...")
        from scripts.generate_data import generate_synthetic_data
        df = generate_synthetic_data()

    # --- Statistical Analysis ---
    print("\n--- Statistical Analysis ---")
    print(df.describe())
    
    # Correlation Heatmap (only numeric columns)
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.savefig('static/plots/correlation_matrix.png')
    print("Saved correlation matrix to static/plots/correlation_matrix.png")

    # Distribution of Target
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Dropout_Status', data=df)
    plt.title('Dropout Status Distribution')
    plt.savefig('static/plots/target_distribution.png')
    print("Saved target distribution plot.")

    # --- Preprocessing & Modeling ---
    X = df.drop(['Student_ID', 'Dropout_Probability', 'Dropout_Status'], axis=1)
    y = df['Dropout_Status']

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

    print(f"\nCategorical features: {list(categorical_cols)}")
    print(f"Numerical features: {list(numerical_cols)}")

    # Create preprocessing pipeline
    # OneHotEncode categorical, Scale numerical
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ])

    # Define model
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train
    print("\nTraining Random Forest Model...")
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Feature Importance
    # Accessing feature names after transformation is a bit tricky with Pipelines, 
    # but we can get it from the onehotencoder
    
    # Get feature names from one-hot encoder
    ohe = model.named_steps['preprocessor'].named_transformers_['cat']
    ohe_feature_names = ohe.get_feature_names_out(categorical_cols)
    feature_names = np.r_[numerical_cols, ohe_feature_names]
    
    importances = model.named_steps['classifier'].feature_importances_
    
    # Create DataFrame for plotting
    feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(10))
    plt.title('Top 10 Important Features')
    plt.tight_layout()
    plt.savefig('static/plots/feature_importance.png')
    print("Saved feature importance plot.")

    # Save Model
    joblib.dump(model, 'model_artifacts/dropout_model.pkl')
    print("Model saved to model_artifacts/dropout_model.pkl")
    
    # Save a sample of the data for the frontend to use as template if needed
    df.head().to_csv('model_artifacts/sample_data.csv', index=False)

if __name__ == "__main__":
    train_and_analyze()
