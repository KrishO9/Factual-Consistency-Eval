import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = 'valhalla/distilbart-mnli-12-1'
TOKENIZER_MAX_LENGTH = 512

USB_REPO_PATH = "usb_raw" 
FIB_TRAIN_PATH = 'data/fib-train.csv'
FIB_VAL_PATH = 'data/fib-val.csv'
FIB_TEST_PATH = 'data/fib-test.csv'
USB_TRAIN_PATH = 'data/usb-train.csv'
USB_VAL_PATH = 'data/usb-val.csv'

# --- QLoRA & PEFT Config ---
QLORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.1,
    "bias": "none",
    "task_type": "SEQ_CLS",
    "target_modules": ['k_proj', 'v_proj', 'q_proj', 'out_proj', 'fc1', 'fc2'],
}

# --- Base Training Arguments ---
BASE_TRAINING_ARGS = {
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "gradient_accumulation_steps": 4,
    "optim": 'paged_adamw_32bit',
    "learning_rate": 5e-5,
    "bf16": False,
    "max_steps": -1,
    "logging_steps": 20,
    "save_strategy": "steps",
    "save_steps": 20,
    "evaluation_strategy": "steps",
    "eval_steps": 20,
    "greater_is_better": True,
    "load_best_model_at_end": False,
}