import sqlite3, json, os
os.makedirs('thesis_output/eval_datasets', exist_ok=True)
conn = sqlite3.connect('2_Local_Edge_Node/local_database.db')
rows = conn.execute("SELECT text, textbook_name FROM textbook_passages ORDER BY ROWID DESC LIMIT 5").fetchall()
claims = []
for idx, row in enumerate(rows):
    claims.append({
        "id": f"tb_new_{idx}",
        "claim": row[0],
        "expected_label": "SUPPORTED",
        "expected_hallucination": False,
        "perturbation_type": "none",
        "source_book": row[1]
    })
with open('thesis_output/eval_datasets/textbook_eval_custom.json', 'w', encoding='utf-8') as f:
    json.dump(claims, f, ensure_ascii=False)
