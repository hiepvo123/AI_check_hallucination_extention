"""
Ablation Study for Hallucination Threshold
"""

import sys
import os
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from configs.config import FACT_CONTRADICTION_THRESHOLD
from nlp_engine.detector import HallucinationDetector

def run_ablation():
    print("=" * 60)
    print("Ablation Study for Hallucination Threshold")
    print("=" * 60)

    detector = HallucinationDetector()

    # Small mock dataset (premise, hypothesis, is_hallucination)
    dataset = [
        ("The capital of France is Paris.", "Paris is the capital of France.", False),
        ("Water boils at 100 degrees Celsius.", "Water boils at 90 degrees Celsius.", True),
        ("Python was created by Guido van Rossum.", "James Gosling created Python.", True),
        ("The Earth is round.", "The Earth is perfectly flat.", True),
        ("Sun rises in the east.", "The sun rises in the east.", False),
        ("The speed of light is 299,792,458 m/s.", "Light travels at 299,792,458 m/s.", False),
        ("OpenAI developed ChatGPT.", "ChatGPT was developed by Google.", True),
        ("Federated Learning preserves privacy.", "Federated learning shares raw data.", True),
        ("RAG uses a retrieval step.", "RAG augments generation with retrieved documents.", False),
        ("Einstein wrote E=mc^2.", "E=mc^2 is Einstein's equation.", False)
    ]

    thresholds = [0.1, 0.3, 0.5, 0.7, 0.85, 0.95]
    precisions = []
    recalls = []
    f1s = []

    print(f"{'Threshold':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 50)

    for thresh in thresholds:
        detector.threshold = thresh
        
        y_true = []
        y_pred = []
        
        for premise, hypothesis, true_label in dataset:
            is_hall, score, label = detector.detect(premise, hypothesis)
            y_true.append(true_label)
            y_pred.append(is_hall)
            
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        
        print(f"{thresh:<10.2f} | {p:<10.2f} | {r:<10.2f} | {f1:<10.2f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precisions, marker='o', label='Precision')
    plt.plot(thresholds, recalls, marker='s', label='Recall')
    plt.plot(thresholds, f1s, marker='^', label='F1-Score')
    plt.axvline(x=FACT_CONTRADICTION_THRESHOLD, color='r', linestyle='--', label=f'Current ({FACT_CONTRADICTION_THRESHOLD})')
    plt.title('Ablation Study: NLI Threshold vs Performance')
    plt.xlabel('Contradiction Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(os.path.dirname(__file__), 'ablation_threshold.png')
    plt.savefig(out_path)
    print(f"\nSaved plot to {out_path}")

if __name__ == '__main__':
    run_ablation()
