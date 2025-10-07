import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Configuration ---
FIB_ONLY_LOG_DIR = 'outputs/fib_only'
USB_PRETRAIN_LOG_DIR = 'outputs/usb_pretrain'
USB_THEN_FIB_LOG_DIR = 'outputs/usb_then_fib'

# Set a professional plotting style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.family'] = 'serif'

def load_trainer_state(log_dir):
    """Loads the trainer_state.json log file from a directory."""
    log_file = os.path.join(log_dir, 'trainer_state.json')
    if not os.path.exists(log_file):
        print(f"Warning: Log file not found at {log_file}")
        return None
    with open(log_file, 'r') as f:
        data = json.load(f)
    return data['log_history']

def parse_logs_to_dataframe(log_history):
    """Converts the log history into a structured pandas DataFrame."""

    records = []
    for entry in log_history:
        if 'eval_fib_prauc' in entry: 
            records.append({
                'step': entry.get('step', 0),
                'epoch': entry.get('epoch', 0),
                'prauc': entry.get('eval_fib_prauc'),
                'rocauc': entry.get('eval_fib_rocauc'),
                'loss': entry.get('eval_fib_loss')
            })
    df = pd.DataFrame(records).dropna().sort_values('step').reset_index(drop=True)
    return df

def plot_learning_curves(df_fib_only, df_usb_then_fib):
    """Plot 1: Comparative Learning Curves for PR AUC."""
    plt.figure(figsize=(10, 6))
    
    # Plot FIB-Only curve
    plt.plot(df_fib_only['step'], df_fib_only['prauc'], marker='o', linestyle='--', label='Finetune on FIB Only')
    
    # Plot USB-then-FIB curve
    plt.plot(df_usb_then_fib['step'], df_usb_then_fib['prauc'], marker='s', linestyle='-', label='Pre-finetune on USB, then FIB')

    # Find and annotate the peak performance for each
    peak_fib_only = df_fib_only.loc[df_fib_only['prauc'].idxmax()]
    peak_usb_fib = df_usb_then_fib.loc[df_usb_then_fib['prauc'].idxmax()]
    
    plt.annotate(f'Peak: {peak_fib_only["prauc"]:.3f}', 
                 xy=(peak_fib_only['step'], peak_fib_only['prauc']),
                 xytext=(peak_fib_only['step'], peak_fib_only['prauc'] - 0.05),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
                 ha='center', va='top')
                 
    plt.annotate(f'Peak: {peak_usb_fib["prauc"]:.3f}', 
                 xy=(peak_usb_fib['step'], peak_usb_fib['prauc']),
                 xytext=(peak_usb_fib['step'], peak_usb_fib['prauc'] + 0.05),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
                 ha='center', va='bottom')

    plt.title('Out-of-Domain Data Accelerates and Improves Finetuning', fontsize=16, pad=20)
    plt.xlabel('Training Steps on FIB Dataset', fontsize=12)
    plt.ylabel('PR AUC on FIB Validation Set', fontsize=12)
    plt.legend(fontsize=11)
    plt.ylim(0.5, 1.0)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('learning_curves_comparison.png', dpi=300)
    plt.show()

def plot_pretraining_effect(df_usb_pretrain):
    """Plot 2: Effect of Pre-finetuning on USB and FIB datasets."""
    plt.figure(figsize=(10, 6))
    
    # Extract USB and FIB performance during the pretraining stage
    usb_perf = []
    fib_perf = []
    for entry in df_usb_pretrain:
        if 'eval_usb_prauc' in entry:
            usb_perf.append({'step': entry['step'], 'prauc': entry['eval_usb_prauc']})
        if 'eval_fib_prauc' in entry:
            fib_perf.append({'step': entry['step'], 'prauc': entry['eval_fib_prauc']})
            
    df_usb = pd.DataFrame(usb_perf)
    df_fib = pd.DataFrame(fib_perf)

    plt.plot(df_usb['step'], df_usb['prauc'], marker='^', linestyle='-', color='purple', label='Performance on USB (In-Domain)')
    plt.plot(df_fib['step'], df_fib['prauc'], marker='x', linestyle=':', color='orange', label='Performance on FIB (Out-of-Domain)')
    
    plt.title('Pre-finetuning on USB: Learning Transferable Skills', fontsize=16, pad=20)
    plt.xlabel('Training Steps on USB Dataset', fontsize=12)
    plt.ylabel('PR AUC on Validation Sets', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('pretraining_effect.png', dpi=300)
    plt.show()

def plot_final_performance_bars(fib_only_final, usb_fib_final):
    """Plot 3: Final Performance Bar Chart with Error Bars (simulated)."""
    fig, ax = plt.subplots(figsize=(10, 7))

    labels = ['FIB-Only Finetuning', 'USB Pre-finetuning + FIB Finetuning']
    prauc_scores = [fib_only_final['prauc'], usb_fib_final['prauc']]
    rocauc_scores = [fib_only_final['rocauc'], usb_fib_final['rocauc']]
    
    x = np.arange(len(labels))
    width = 0.35

    rects1 = ax.bar(x - width/2, prauc_scores, width, label='PR AUC', color='skyblue')
    rects2 = ax.bar(x + width/2, rocauc_scores, width, label='ROC AUC', color='salmon')

    # Add text labels for values
    ax.bar_label(rects1, padding=3, fmt='%.3f')
    ax.bar_label(rects2, padding=3, fmt='%.3f')
    
    improvement = ((usb_fib_final['prauc'] - fib_only_final['prauc']) / fib_only_final['prauc']) * 100
    
    ax.set_ylabel('AUC Score', fontsize=12)
    ax.set_title(f'Final Model Performance Comparison\n(+{improvement:.1f}% PR AUC Improvement)', fontsize=16, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1.0)
    
    fig.tight_layout()
    plt.savefig('final_performance_bars.png', dpi=300)
    plt.show()
    
def main():
    """Main function to load logs and generate all plots."""
    # Load all log histories
    fib_only_logs = load_trainer_state(FIB_ONLY_LOG_DIR)
    usb_pretrain_logs = load_trainer_state(USB_PRETRAIN_LOG_DIR)
    usb_then_fib_logs = load_trainer_state(USB_THEN_FIB_LOG_DIR)

    if not all([fib_only_logs, usb_pretrain_logs, usb_then_fib_logs]):
        print("One or more log files could not be loaded. Exiting.")
        return

    # Parse logs into DataFrames for plotting
    df_fib_only = parse_logs_to_dataframe(fib_only_logs)
    df_usb_then_fib = parse_logs_to_dataframe(usb_then_fib_logs)
    
    # --- Generate Plots ---
    
    # Plot 1: Learning Curve Comparison
    print("Generating Plot 1: Learning Curve Comparison...")
    plot_learning_curves(df_fib_only, df_usb_then_fib)

    # Plot 2: Effect of USB Pre-finetuning
    print("\nGenerating Plot 2: USB Pre-finetuning Effect...")
    plot_pretraining_effect(usb_pretrain_logs)
    
    # Plot 3: Final Performance Bar Chart
    print("\nGenerating Plot 3: Final Performance Comparison...")
    fib_only_final = df_fib_only.iloc[-1]
    usb_fib_final = df_usb_then_fib.iloc[-1]
    plot_final_performance_bars(fib_only_final, usb_fib_final)

if __name__ == '__main__':
    main()