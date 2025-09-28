import pandas as pd
import os

def load_job_data():
    """Load the fake job postings dataset"""
    try:
        # Use absolute path that we know works
        file_path = 'C:/Users/nehas/OneDrive/Desktop/Python/fake_job_detector/data/fake_job_postings.csv'
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully!")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def explore_data(df):
    """Basic exploration of the dataset"""
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst few rows:")
    print(df.head())
    print("\nTarget variable distribution:")
    print(df['fraudulent'].value_counts())

if __name__ == "__main__":
    df = load_job_data()
    if df is not None:
        explore_data(df)