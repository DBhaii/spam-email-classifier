import os
import urllib.request
import zipfile
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
DATA_DIR = "data"
RAW_DATA_PATH = os.path.join(DATA_DIR, "SMSSpamCollection")
CSV_DATA_PATH = os.path.join(DATA_DIR, "spam.csv")

def download_data():
    """Downloads and extracts the SMS Spam Collection dataset."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Downloading dataset from {DATA_URL}...")
        zip_path = os.path.join(DATA_DIR, "smsspamcollection.zip")
        urllib.request.urlretrieve(DATA_URL, zip_path)
        
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
            
        os.remove(zip_path)
        print("Dataset downloaded and extracted.")
    else:
        print("Raw dataset already exists.")

def load_data():
    """Loads the dataset into a pandas DataFrame."""
    if not os.path.exists(RAW_DATA_PATH):
        download_data()
        
    print(f"Loading data from {RAW_DATA_PATH}...")
    # The dataset is tab-separated, with columns 'label' and 'message'
    df = pd.read_csv(RAW_DATA_PATH, sep='\t', header=None, names=['label', 'message'])
    
    # Save as CSV for easier inspection later
    df.to_csv(CSV_DATA_PATH, index=False)
    print(f"Data saved to {CSV_DATA_PATH}")
    
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(f"Total rows: {len(df)}")
