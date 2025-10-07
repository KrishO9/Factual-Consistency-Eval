import numpy as np
import torch.nn.functional as F
import transformers
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from typing import Dict

def preprocess_logits_for_metrics(logits, labels):
    """
    Returns the probability of contradiction (label 0).
    We drop the 'neutral' logit (index 1) before softmax.
    """
    probs = F.softmax(logits[0][:, [0, 2]], dim=1)[:, 0]
    return probs

def compute_metrics(eval_pred: transformers.EvalPrediction) -> Dict[str, float]:
    """Computes PR-AUC, ROC-AUC, Precision, and Recall."""

    labels = eval_pred.label_ids # <-- Labels are taken from eval_pred
    probs = eval_pred.predictions
    
    # Remap labels: contradiction (0) -> 1, entailment (2) -> 0
    # This treats 'contradiction' as the positive class for metric calculation.
    # Neutral (1) is not present in eval_pred.label_ids usually, but handled if it were.
    labels_remapped = np.where(labels == 2, 0, 1)

    # Threshold for precision/recall calculation
    probs_thresholded = np.where(probs >= 0.80, 1, 0)

    pr_auc = average_precision_score(labels_remapped, probs)
    roc_auc = roc_auc_score(labels_remapped, probs)
    recall = recall_score(labels_remapped, probs_thresholded, zero_division=0)
    precision = precision_score(labels_remapped, probs_thresholded, zero_division=0)

    return {'prauc': pr_auc, 'rocauc': roc_auc, 'recall': recall, 'precision': precision}