"""
Member 4: Knowledge Graph, Evaluation & System Integration
Module: Evaluation Metrics Calculator
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, mean_squared_error, mean_absolute_error
from typing import Dict, List

def calculate_evaluation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    initial_mastery: np.ndarray,
    final_mastery: np.ndarray,
    rewards: List[float]
) -> Dict[str, float]:
    """Computes all 10 project metrics across ML, RL, and Educational performance."""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    mse = mean_squared_error(y_true, y_prob)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_prob)
    
    # Educational Metrics
    z_score = (final_mastery.mean() - initial_mastery.mean()) / (initial_mastery.std() + 1e-6)
    learning_gain = (final_mastery.mean() - initial_mastery.mean()) / (1.0 - initial_mastery.mean() + 1e-6)
    cumulative_reward = float(np.sum(rewards))
    
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Z-score": z_score,
        "Learning Gain": learning_gain,
        "Cumulative Reward": cumulative_reward
    }
