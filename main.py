# main.py
import argparse
import os
from transformers import TrainingArguments
from src import config, model, dataset, utils, trainer, evaluate
import time

def run_fib_only(model_obj, tokenizer, fib_ds, usb_ds):
    print("\n" + "="*50)
    print("      RUNNING EXPERIMENT: FINETUNE ON FIB ONLY")
    print("="*50 + "\n")
    
    training_args = TrainingArguments(
        output_dir='outputs/fib_only',
        num_train_epochs=10,
        report_to="wandb",
        run_name=f"fib-only-{int(time.time())}",
        metric_for_best_model='eval_fib_rocauc',
        **config.BASE_TRAINING_ARGS,
    )
    
    fib_trainer = trainer.CustomTrainer(
        model=model_obj,
        args=training_args,
        train_dataset=fib_ds['train'],
        eval_dataset={'fib': fib_ds['val']},
        compute_metrics=utils.compute_metrics,
        preprocess_logits_for_metrics=utils.preprocess_logits_for_metrics,
        eval_before_train=True
    )
    
    fib_trainer.train()
    
    evaluate.run_evaluation(fib_trainer, fib_ds['val'], "FIB-Only (Val Set)")
    evaluate.run_evaluation(fib_trainer, fib_ds['test'], "FIB-Only (Test Set)")


def run_usb_then_fib(model_obj, tokenizer, fib_ds, usb_ds):
    print("\n" + "="*50)
    print("    RUNNING EXPERIMENT: PRE-FINETUNE ON USB, THEN FIB")
    print("="*50 + "\n")
    
    # --- Stage 1: Pre-finetune on USB ---
    print("\n--- STAGE 1: Pre-finetuning on USB ---")
    usb_training_args = TrainingArguments(
        output_dir='outputs/usb_pretrain',
        num_train_epochs=3,
        metric_for_best_model='eval_usb_rocauc',
        **config.BASE_TRAINING_ARGS,
    )
    
    usb_trainer = trainer.CustomTrainer(
        model=model_obj, # Pass the same model object
        args=usb_training_args,
        train_dataset=usb_ds['train'],
        eval_dataset={'usb': usb_ds['val'], 'fib': fib_ds['val']},
        compute_metrics=utils.compute_metrics,
        preprocess_logits_for_metrics=utils.preprocess_logits_for_metrics,
        eval_before_train=False # Already evaluated by non-finetuned
    )
    usb_trainer.train()
    print("\n--- Finished Pre-finetuning on USB. Evaluating intermediate model... ---")
    evaluate.run_evaluation(usb_trainer, fib_ds['val'], "After USB Pre-training (FIB Val Set)")

    # --- Stage 2: Finetune on FIB ---
    print("\n--- STAGE 2: Finetuning on FIB ---")
    fib_training_args = TrainingArguments(
        output_dir='outputs/usb_then_fib',
        num_train_epochs=10,
        metric_for_best_model='eval_fib_rocauc',
        **config.BASE_TRAINING_ARGS,
    )
    
    # The `model_obj` has been updated in-place with the PEFT adapters from USB training
    fib_trainer = trainer.CustomTrainer(
        model=model_obj,
        args=fib_training_args,
        train_dataset=fib_ds['train'],
        eval_dataset={'fib': fib_ds['val']},
        compute_metrics=utils.compute_metrics,
        preprocess_logits_for_metrics=utils.preprocess_logits_for_metrics,
        eval_before_train=False # Don't re-evaluate before this stage
    )
    fib_trainer.train()
    
    evaluate.run_evaluation(fib_trainer, fib_ds['val'], "USB+FIB (Val Set)")
    evaluate.run_evaluation(fib_trainer, fib_ds['test'], "USB+FIB (Test Set)")


def main():
    parser = argparse.ArgumentParser(description="Run Hallucination Detection Finetuning Experiments.")
    parser.add_argument(
        "--experiment", 
        type=str, 
        required=True,
        choices=["fib_only", "usb_then_fib", "all"],
        help="The experiment to run."
    )
    args = parser.parse_args()

    # --- Shared Setup ---
    os.makedirs('outputs', exist_ok=True)
    model_obj, tokenizer = model.create_model_and_tokenizer()
    fib_ds, usb_ds = dataset.load_and_tokenize_datasets(tokenizer)
    
    # --- Non-Finetuned Baseline Evaluation ---
    base_trainer = trainer.CustomTrainer(model=model_obj, eval_dataset={'fib': fib_ds['val']})
    print("\n--- Evaluating Non-Finetuned Base Model ---")
    evaluate.run_evaluation(base_trainer, fib_ds['val'], "Non-Finetuned (FIB Val Set)")

    # --- Run Selected Experiment(s) ---
    if args.experiment == "fib_only":
        run_fib_only(model_obj, tokenizer, fib_ds, usb_ds)
    elif args.experiment == "usb_then_fib":
        run_usb_then_fib(model_obj, tokenizer, fib_ds, usb_ds)
    elif args.experiment == "all":
        # Create a fresh model for each experiment to ensure no state leakage
        model1, tokenizer1 = model.create_model_and_tokenizer()
        run_fib_only(model1, tokenizer1, fib_ds, usb_ds)
        
        model2, tokenizer2 = model.create_model_and_tokenizer()
        run_usb_then_fib(model2, tokenizer2, fib_ds, usb_ds)

if __name__ == "__main__":
    main()