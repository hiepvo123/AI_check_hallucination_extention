"""
FEVER (Fact Extraction and VERification) Evaluation Script
"""

import sys
import os
import json
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nlp_engine.detector import HallucinationDetector

def run_fever_evaluation():
    print("=" * 60)
    print("FEVER Dataset Evaluation")
    print("=" * 60)

    # We mock a small FEVER dataset since we don't have the full one downloaded
    # Format: {"id": X, "label": "SUPPORTS" | "REFUTES", "claim": "...", "evidence": "..."}
    # For hallucination detection, SUPPORTS -> Safe (False), REFUTES -> Hallucination (True)
    
    mock_fever_data = [
        {"claim": "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.", 
         "evidence": "He then played John Amsterdam in the short-lived Fox television series New Amsterdam (2008).", 
         "label": "SUPPORTS"},
        {"claim": "Roman Atwood is a content creator.", 
         "evidence": "Roman Bernard Atwood (born May 28, 1983) is an American YouTube personality, comedian, vlogger and pranker.", 
         "label": "SUPPORTS"},
        {"claim": "History of art includes architecture, dance, sculpture, music, painting, poetry, literature, and other forms.", 
         "evidence": "The history of art focuses on objects made by humans in visual form for aesthetic purposes.", 
         "label": "SUPPORTS"},
        {"claim": "Adrienne Bailon is an accountant.", 
         "evidence": "Adrienne Eliza Houghton (née Bailon; born October 24, 1983) is an American singer, actress, and talk show host.", 
         "label": "REFUTES"},
        {"claim": "Homer wrote the Iliad and the Odyssey.", 
         "evidence": "Homer is the presumed author of the Iliad and the Odyssey, two epic poems that are the foundational works of ancient Greek literature.", 
         "label": "SUPPORTS"},
        {"claim": "Peggy Sue Got Married is a Egyptian film.", 
         "evidence": "Peggy Sue Got Married is a 1986 American comedy-drama film directed by Francis Ford Coppola.", 
         "label": "REFUTES"},
        {"claim": "Stranger Things is set in the 1980s.", 
         "evidence": "Stranger Things is an American science fiction horror web television series. Set in the fictional town of Hawkins, Indiana, in the 1980s.", 
         "label": "SUPPORTS"},
        {"claim": "The Great Wall of China is visible from the Moon with the naked eye.", 
         "evidence": "The Great Wall of China is not visible from the Moon without aid, a common myth.", 
         "label": "REFUTES"},
        {"claim": "Albert Einstein won the Nobel Prize for his theory of relativity.", 
         "evidence": "He received the 1921 Nobel Prize in Physics 'for his services to theoretical physics, and especially for his discovery of the law of the photoelectric effect', a pivotal step in the development of quantum theory.", 
         "label": "REFUTES"},
        {"claim": "Water boils at 100 degrees Celsius at sea level.", 
         "evidence": "The boiling point of water is 100 °C (212 °F) at standard pressure.", 
         "label": "SUPPORTS"},
    ]

    detector = HallucinationDetector()
    y_true = []
    y_pred = []

    print("Evaluating claims...")
    for idx, item in enumerate(mock_fever_data):
        true_is_hall = (item["label"] == "REFUTES")
        is_hall, score, nli_label = detector.detect(item["evidence"], item["claim"])
        
        y_true.append(true_is_hall)
        y_pred.append(is_hall)
        
        print(f"[{idx+1}/{len(mock_fever_data)}] Claim: {item['claim'][:40]}... -> True: {true_is_hall}, Pred: {is_hall} (Score: {score:.2f})")

    acc = accuracy_score(y_true, y_pred)
    print("\nEvaluation Results:")
    print("-" * 50)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Safe", "Hallucination"], zero_division=0))

if __name__ == "__main__":
    run_fever_evaluation()
