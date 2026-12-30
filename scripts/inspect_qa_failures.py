import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('thesis_output/qa_test_report.json', encoding='utf-8') as f:
    data = json.load(f)

print("=" * 70)
print(f"FAILED TEST CASES ANALYSIS ({data['summary']['failed']}/{data['summary']['total']})")
print("=" * 70)

for t in data['test_cases']:
    if not t['passed']:
        print(f"ID:       {t['test_id']} ({t['category']})")
        print(f"Claim:    {t['claim']}")
        print(f"Expected: {t['expected']} | Actual: {t['actual']} (Conf: {t['confidence']}%)")
        print(f"Source:   {t['top_source']}")
        print(f"Expl:     {t['explanation']}")
        print("-" * 70)
