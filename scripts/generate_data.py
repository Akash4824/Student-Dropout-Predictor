import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_data(num_samples=1000, save_path='data/student_data.csv'):
    np.random.seed(42)
    random.seed(42)

    data = {
        'Student_ID': np.arange(1001, 1001 + num_samples),
        'Gender': np.random.choice(['Male', 'Female'], num_samples),
        'Age': np.random.randint(17, 30, num_samples),
        'Marital_Status': np.random.choice(['Single', 'Married'], num_samples, p=[0.9, 0.1]),
        'Attendance_Rate': np.random.uniform(50, 100, num_samples).round(2),
        'GPA_Previous_Semester': np.random.uniform(0.0, 4.0, num_samples).round(2),
        'Parent_Income': np.random.normal(50000, 15000, num_samples).round(0),
        'Study_Hours_Per_Week': np.random.randint(0, 40, num_samples),
        'Distance_From_Home_Km': np.random.uniform(1, 50, num_samples).round(1),
        'Tuition_Payments_Late': np.random.choice([0, 1], num_samples, p=[0.8, 0.2]), # 0: No, 1: Yes
        'Part_Time_Job': np.random.choice(['No', 'Yes'], num_samples)
    }

    df = pd.DataFrame(data)

    # Define logic for dropout probability to make the data realistic
    # Lower attendance, lower GPA, lower income, late payments increase risk.
    
    def calculate_dropout_probability(row):
        score = 0
        if row['Attendance_Rate'] < 70: score += 3
        if row['GPA_Previous_Semester'] < 2.0: score += 4
        if row['Parent_Income'] < 30000: score += 2
        if row['Tuition_Payments_Late'] == 1: score += 3
        if row['Study_Hours_Per_Week'] < 5: score += 1
        if row['Age'] > 25: score += 1
        if row['Distance_From_Home_Km'] > 30: score += 1
        
        # Add some random noise
        score += np.random.normal(0, 1)
        
        # Normalize roughly to probability 0-1 (sigmoid-ish)
        # Using a simple threshold logic for the label, or probability
        prob = 1 / (1 + np.exp(-(score - 5))) # Shifted sigmoid
        return prob

    df['Dropout_Probability'] = df.apply(calculate_dropout_probability, axis=1)
    df['Dropout_Status'] = df['Dropout_Probability'].apply(lambda x: 1 if x > 0.5 else 0) # 1 = Dropout, 0 = Graduate

    # Clean up absolute nonsense (e.g. negative income)
    df['Parent_Income'] = df['Parent_Income'].clip(lower=0)

    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    df.to_csv(save_path, index=False)
    print(f"Dataset generated with {num_samples} samples and saved to {save_path}")
    print(df['Dropout_Status'].value_counts())
    return df

if __name__ == "__main__":
    generate_synthetic_data()
