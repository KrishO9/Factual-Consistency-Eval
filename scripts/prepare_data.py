import pandas as pd
import subprocess
import os
import sys
import nltk
from sklearn.model_selection import train_test_split
from datasets import load_dataset

# Add src to path to import config
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src import config

def prepare_fib_data():
    """Loads, cleans, splits, and saves the FIB dataset."""

    fib_ds = load_dataset('r-three/fib', split='test')
    fib_df = fib_ds.to_pandas()
    
    fib_df = fib_df[fib_df['dataset'] == 'xsum']
    fib_df = fib_df.explode('list_choices')
    fib_df['list_choices'] = fib_df['list_choices'].apply(lambda x: x.strip())
    fib_df = fib_df.drop_duplicates(subset=['input', 'list_choices'])
    
    # Create labels: 0 for contradiction, 2 for entailment
    fib_df.loc[fib_df['correct_choice'] == fib_df['list_choices'], 'label'] = 2
    fib_df.loc[fib_df['correct_choice'] != fib_df['list_choices'], 'label'] = 0
    fib_df['label'] = fib_df['label'].astype(int)
    
    # Split by source document to prevent leakage
    source_grouped = fib_df.groupby('input').agg(label_count=('label', 'size')).reset_index()
    input_train, input_val_test = train_test_split(source_grouped['input'], test_size=0.2, random_state=42)
    input_val, input_test = train_test_split(input_val_test, test_size=0.5, random_state=42)

    fib_train = fib_df[fib_df['input'].isin(input_train)]
    fib_val = fib_df[fib_df['input'].isin(input_val)]
    fib_test = fib_df[fib_df['input'].isin(input_test)]
    
    # Balance datasets to have 1 consistent and 1 inconsistent summary per doc
    fib_train = fib_train.drop_duplicates(subset=['input', 'label'], keep='first')
    fib_val = fib_val.drop_duplicates(subset=['input', 'label'], keep='first')
    fib_test = fib_test.drop_duplicates(subset=['input', 'label'], keep='first')
    
    print(f"FIB split sizes: Train={len(fib_train)}, Val={len(fib_val)}, Test={len(fib_test)}")

    # Save to CSV
    fib_train.to_csv(config.FIB_TRAIN_PATH, index=False)
    fib_val.to_csv(config.FIB_VAL_PATH, index=False)
    fib_test.to_csv(config.FIB_TEST_PATH, index=False)
    print("FIB data saved.")

def prepare_usb_data():
    """Clones the USB repo, generates the dataset, and saves it."""
    print("\n--- Preparing USB dataset ---")
    if not os.path.exists(config.USB_REPO_PATH):
        print("Cloning USB repository...")
        subprocess.run(['git', 'clone', 'https://github.com/kukrishna/usb.git', config.USB_REPO_PATH], check=True)
    
    usb_dir = config.USB_REPO_PATH
    if not os.path.exists(os.path.join(usb_dir, 'task_datasets')):
        print("Generating USB datasets...")
        subprocess.run(['tar', '-xf', 'raw_annotations.tar.gz'], cwd=usb_dir, check=True)
        subprocess.run(['bash', 'create_all_datasets.sh'], cwd=usb_dir, check=True)
        #subprocess.run(['wsl', 'bash', 'create_all_datasets.sh'], cwd=usb_dir, check=True)

    train_path = os.path.join(usb_dir, 'task_datasets/all/factuality_classification/train.jsonl')
    val_path = os.path.join(usb_dir, 'task_datasets/all/factuality_classification/validation.jsonl')
    
    usb_train = pd.read_json(train_path, lines=True)
    usb_val = pd.read_json(val_path, lines=True)
    
    for df in [usb_train, usb_val]:
        df['source'] = df['input_lines'].apply(lambda x: ' '.join(line for line in x))
        # Remap labels: 1 (before/inconsistent) -> 0, 0 (after/consistent) -> 2
        df['label'] = df['label'].apply(lambda x: 0 if x == 1 else 2)
    
    print(f"USB split sizes: Train={len(usb_train)}, Val={len(usb_val)}")
    
    # Save to CSV
    usb_train.to_csv(config.USB_TRAIN_PATH, index=False)
    usb_val.to_csv(config.USB_VAL_PATH, index=False)
    print("USB data saved.")

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    nltk.download('punkt')
    prepare_fib_data()
    prepare_usb_data()
    print("\nData preparation complete.")