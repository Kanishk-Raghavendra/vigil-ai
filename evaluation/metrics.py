from typing import Dict, Any, List

class MetricsCalculator:
    """Computes FPR, Precision, Recall, F1 Score, and Temporal_FPR."""
    
    @staticmethod
    def calculate_classification_metrics(
        tp: int, fp: int, tn: int, fn: int
    ) -> Dict[str, float]:
        total = tp + fp + tn + fn
        accuracy = (tp + tn) / float(total) if total > 0 else 0.0
        precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fpr": round(fpr, 4),
            "f1_score": round(f1, 4)
        }
