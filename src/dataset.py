from datasets import load_dataset
from collections import Counter
from . import config

def load_and_tokenize_datasets(tokenizer):
    """Loads FIB and USB datasets from CSVs and tokenizes them."""
    
    # --- Load FIB ---
    fib_files = {
        'train': config.FIB_TRAIN_PATH,
        'val': config.FIB_VAL_PATH,
        'test': config.FIB_TEST_PATH
    }
    fib_ds = load_dataset('csv', data_files=fib_files)
    fib_ds = fib_ds.rename_column('input', 'premise').rename_column('list_choices', 'hypothesis')
    print(f"FIB Label distribution - Train: {Counter(fib_ds['train']['label'])}")

    # --- Load USB ---
    usb_files = {
        'train': config.USB_TRAIN_PATH,
        'val': config.USB_VAL_PATH
    }
    usb_ds = load_dataset('csv', data_files=usb_files)
    usb_ds = usb_ds.rename_column('source', 'premise').rename_column('summary_sent', 'hypothesis')
    print(f"USB Label distribution - Train: {Counter(usb_ds['train']['label'])}")
    
    # --- Tokenization ---
    def tokenize_fn(row):
        return tokenizer(
            row['premise'], 
            row['hypothesis'], 
            truncation='only_first', 
            padding='max_length', 
            max_length=config.TOKENIZER_MAX_LENGTH
        )

    tokenized_fib = fib_ds.map(tokenize_fn, batched=True)
    tokenized_usb = usb_ds.map(tokenize_fn, batched=True)

    return tokenized_fib, tokenized_usb