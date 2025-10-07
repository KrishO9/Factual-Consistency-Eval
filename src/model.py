# src/model.py
import torch
from transformers import BartForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from . import config

def create_model_and_tokenizer():
    """Loads the model with 4-bit quantization and PEFT config, and the tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    model = BartForSequenceClassification.from_pretrained(
        config.MODEL_ID, 
        quantization_config=bnb_config, 
        device_map='auto', 
        num_labels=3
    )

    peft_config = LoraConfig(**config.QLORA_CONFIG)
    
    model.enable_input_require_grads()
    peft_model = get_peft_model(model, peft_config)
    
    print_trainable_parameters(peft_model)
    
    return peft_model, tokenizer

def print_trainable_parameters(model):
    """Prints the number of trainable parameters in the model."""
    
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    trainable_prop = 100 * trainable_params / all_param
    print(f"All params: {all_param:,} | Trainable: {trainable_params:,} ({trainable_prop:.2f}%)")