import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_curve, recall_score, precision_score
import torch
import torch.nn.functional as F

def visualize_preds(y, y_pred, model_name):
    """Generates and displays the 4-panel evaluation plot from the notebooks."""

    df = pd.DataFrame({'label': y, 'pred_proba': y_pred})
    
    rocauc = roc_auc_score(df['label'], df['pred_proba'])
    prauc = average_precision_score(df['label'], df['pred_proba'])
    
    inconsistent = df[df['label'] == 1]['pred_proba']
    consistent = df[df['label'] == 0]['pred_proba']
    
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4), tight_layout=True)
    title_font_size = 12
    fig.suptitle(f'Evaluation: {model_name}', fontsize=title_font_size + 2, y=1.05)
    
    # Plot ROC
    fpr, tpr, _ = roc_curve(df['label'], df['pred_proba'])
    ax0.plot(fpr, tpr, label='Model')
    ax0.plot([0, 1], [0, 1], label='Random', linestyle='--', color='red')
    ax0.set_xlabel('False Positive Rate')
    ax0.set_ylabel('True Positive Rate')
    ax0.set_title(f'ROC AUC = {rocauc:.3f}', fontsize=title_font_size)
    ax0.legend()
    ax0.grid(True)
    
    # Plot PR Curve
    prec, rec, _ = precision_recall_curve(df['label'], df['pred_proba'])
    baseline = np.sum(df['label']) / len(df)
    ax1.plot(rec, prec, label='Model')
    ax1.axhline(y=baseline, label='Baseline', linestyle='--', color='red')
    ax1.set_xlabel('Recall')
    ax1.set_ylabel('Precision')
    ax1.set_title(f'PR AUC = {prauc:.3f}', fontsize=title_font_size)
    ax1.grid(True)
    
    # Plot Probability Distribution
    ax2.hist(inconsistent, color='red', alpha=0.6, density=True, label='Inconsistent', bins=25)
    ax2.hist(consistent, color='green', alpha=0.6, density=True, label='Consistent', bins=25)
    ax2.set_xlabel('Predicted Probability of Inconsistency')
    ax2.set_ylabel('Density')
    ax2.set_title('Prediction Distributions', fontsize=title_font_size)
    ax2.legend()
    ax2.grid(True)
    
    plt.show()



def run_evaluation(trainer, dataset, title):
    """
    Runs prediction, processes labels, and calls visualization.
    """
    print(f"\n--- Running Final Evaluation: {title} ---")
    
    predictions = trainer.predict(dataset)
    
    # This is the raw output from the trainer. It can be a tuple.
    pred_outputs = predictions.predictions
    labels_raw = predictions.label_ids

    # The raw predictions can be a tuple; the logits are the first element.
    if isinstance(pred_outputs, tuple):
        logits = pred_outputs[0]
    else:
        logits = pred_outputs

    # We still check if it's raw logits or processed probabilities.
    if logits.ndim > 1 and logits.shape[1] > 1:
        print("Detected raw logits. Processing to probabilities...")
        probs_tensor = F.softmax(torch.from_numpy(logits)[:, [0, 2]], dim=1)[:, 0]
        pred_probs = probs_tensor.numpy()
    else:
        pred_probs = logits

    labels_binary = np.where(labels_raw == 2, 0, 1)

    # Now, pred_probs and labels_binary are guaranteed to be 1D arrays of the same length
    visualize_preds(labels_binary, pred_probs, title)

    # Print metrics at different thresholds
    print("Metrics at various thresholds:")
    for threshold in [0.90, 0.80, 0.70, 0.60, 0.50]:
        preds = (pred_probs >= threshold).astype(int)
        recall = recall_score(labels_binary, preds, zero_division=0)
        precision = precision_score(labels_binary, preds, zero_division=0)
        print(f'  Threshold: {threshold:.2f} -> Recall: {recall:.3f}, Precision: {precision:.3f}')