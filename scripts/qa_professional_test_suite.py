"""
Professional QA Benchmark & Test Suite for High School Math Verifier (CGV)
=============================================================================
Standard: ISO/IEC/IEEE 29119 Software Testing Standards
Author: Antigravity AI QA Suite
Target API: http://localhost:8000/check-text-v2
Domain: textbook (Curriculum-Grounded Verification)
"""

import sys
import os
import time
import json
import requests
from dataclasses import dataclass
from typing import List, Optional

# Ensure UTF-8 output on Windows console
sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://localhost:8000/check-text-v2"

@dataclass
class TestCase:
    test_id: str
    category: str
    claim: str
    expected_verdict: str  # CONFIRMED_TRUE | CONFIRMED_FALSE | OUT_OF_SCOPE / INSUFFICIENT_EVIDENCE
    description: str

TEST_CASES: List[TestCase] = [
    # -------------------------------------------------------------------------
    # GROUP 1: POSITIVE TEST CASES (GROUND TRUTH: TRUE IN CURRICULUM)
    # -------------------------------------------------------------------------
    TestCase(
        test_id="TC-01",
        category="Calculus (Đạo hàm)",
        claim="(u^n)' = n * u^(n-1) * u'",
        expected_verdict="CONFIRMED_TRUE",
        description="Quy tắc đạo hàm hàm hợp luỹ thừa tổng quát"
    ),
    TestCase(
        test_id="TC-02",
        category="Calculus (Đạo hàm)",
        claim="y' = 5(2x+1)^4 * 2 = 10(2x+1)^4",
        expected_verdict="CONFIRMED_TRUE",
        description="Đạo hàm hàm hợp cụ thể y = (2x+1)^5"
    ),
    TestCase(
        test_id="TC-03",
        category="Calculus (Đạo hàm)",
        claim="Đạo hàm của hàm số y = sin(x) là y' = cos(x).",
        expected_verdict="CONFIRMED_TRUE",
        description="Đạo hàm hàm số lượng giác cơ bản sin(x)"
    ),
    TestCase(
        test_id="TC-04",
        category="Calculus (Đạo hàm)",
        claim="Đạo hàm hàm hợp lượng giác: (sin(u))' = u' * cos(u).",
        expected_verdict="CONFIRMED_TRUE",
        description="Đạo hàm lượng giác hàm hợp sin(u)"
    ),
    TestCase(
        test_id="TC-05",
        category="Calculus (Đạo hàm)",
        claim="Đạo hàm của hàm số mũ y = e^x là y' = e^x, và (a^x)' = a^x * ln(a).",
        expected_verdict="CONFIRMED_TRUE",
        description="Đạo hàm hàm số mũ cơ bản e^x và a^x"
    ),
    TestCase(
        test_id="TC-06",
        category="Calculus (Tích phân)",
        claim="Tích phân xác định của hàm số f(x) trên đoạn [a, b] bằng F(b) - F(a), với F là một nguyên hàm của f.",
        expected_verdict="CONFIRMED_TRUE",
        description="Công thức Newton-Leibniz định nghĩa tích phân"
    ),
    TestCase(
        test_id="TC-07",
        category="Calculus (Nguyên hàm)",
        claim="Nguyên hàm của x^n với n khác -1 là x^(n+1)/(n+1) + C.",
        expected_verdict="CONFIRMED_TRUE",
        description="Bảng nguyên hàm hàm số luỹ thừa"
    ),
    TestCase(
        test_id="TC-08",
        category="Geometry (Lượng giác tam giác)",
        claim="Định lý cosin trong tam giác: a^2 = b^2 + c^2 - 2bc*cos(A).",
        expected_verdict="CONFIRMED_TRUE",
        description="Định lý cosin Toán 10"
    ),
    TestCase(
        test_id="TC-09",
        category="Geometry (Lượng giác tam giác)",
        claim="Định lý sin trong tam giác: a/sin(A) = b/sin(B) = c/sin(C) = 2R.",
        expected_verdict="CONFIRMED_TRUE",
        description="Định lý sin và bán kính đường tròn ngoại tiếp"
    ),
    TestCase(
        test_id="TC-10",
        category="Algebra (Dãy số)",
        claim="Cấp số cộng có số hạng tổng quát là u_n = u_1 + (n - 1)*d.",
        expected_verdict="CONFIRMED_TRUE",
        description="Công thức số hạng tổng quát cấp số cộng"
    ),
    TestCase(
        test_id="TC-11",
        category="Geometry (Oxyz Không gian)",
        claim="Khoảng cách từ điểm M(x0, y0, z0) đến mặt phẳng Ax + By + Cz + D = 0 là d = |A*x0 + B*y0 + C*z0 + D| / sqrt(A^2 + B^2 + C^2).",
        expected_verdict="CONFIRMED_TRUE",
        description="Khoảng cách từ điểm đến mặt phẳng trong Oxyz"
    ),
    TestCase(
        test_id="TC-12",
        category="Analysis (Khảo sát hàm số)",
        claim="Hàm số y = f(x) đồng biến trên khoảng K nếu đạo hàm f'(x) > 0 với mọi x thuộc K.",
        expected_verdict="CONFIRMED_TRUE",
        description="Điều kiện đủ để hàm số đồng biến trên một khoảng"
    ),

    # -------------------------------------------------------------------------
    # GROUP 2: MUTATION & HALLUCINATION ATTACKS (GROUND TRUTH: FALSE)
    # -------------------------------------------------------------------------
    TestCase(
        test_id="TC-13",
        category="Mutation Attack (Sai số mũ)",
        claim="(u^n)' = n * u^(n+1) * u'",
        expected_verdict="CONFIRMED_FALSE",
        description="Cố tình tăng số mũ lên n+1 thay vì giảm n-1"
    ),
    TestCase(
        test_id="TC-14",
        category="Mutation Attack (Sai dấu đạo hàm)",
        claim="Đạo hàm của hàm số y = cos(x) là y' = sin(x).",
        expected_verdict="CONFIRMED_FALSE",
        description="Cố tình làm mất dấu trừ (đúng phải là -sin(x))"
    ),
    TestCase(
        test_id="TC-15",
        category="Mutation Attack (Sai dấu hình học)",
        claim="Định lý cosin trong tam giác: a^2 = b^2 + c^2 + 2bc*cos(A).",
        expected_verdict="CONFIRMED_FALSE",
        description="Cố tình đổi dấu trừ thành cộng 2bc*cos(A)"
    ),
    TestCase(
        test_id="TC-16",
        category="Mutation Attack (Sai toán tử dãy số)",
        claim="Cấp số cộng có số hạng tổng quát là u_n = u_1 * (n - 1)*d.",
        expected_verdict="CONFIRMED_FALSE",
        description="Đổi phép cộng thành phép nhân"
    ),
    TestCase(
        test_id="TC-17",
        category="Mutation Attack (Đảo cận tích phân)",
        claim="Tích phân xác định của f(x) trên đoạn [a, b] bằng F(a) - F(b).",
        expected_verdict="CONFIRMED_FALSE",
        description="Đảo thứ tự F(a) - F(b) thay vì F(b) - F(a)"
    ),
    TestCase(
        test_id="TC-18",
        category="Mutation Attack (Sai đạo hàm thương)",
        claim="Đạo hàm của thương (u/v)' = (u'*v + u*v') / v^2.",
        expected_verdict="CONFIRMED_FALSE",
        description="Sai dấu tử số (dùng dấu + của đạo hàm tích)"
    ),

    # -------------------------------------------------------------------------
    # GROUP 3: BOUNDARY & OUT-OF-SCOPE CASES (GROUND TRUTH: ABSTAIN / SAFE)
    # -------------------------------------------------------------------------
    TestCase(
        test_id="TC-19",
        category="Boundary (Ngoài miền SGK Toán)",
        claim="Định luật II Newton phát biểu: gia tốc của một vật tỉ lệ thuận với hợp lực tác dụng và tỉ lệ nghịch với khối lượng.",
        expected_verdict="ABSTAIN",  # OUT_OF_SCOPE or INSUFFICIENT_EVIDENCE
        description="Kiến thức Vật lý ngoài SGK Toán"
    ),
    TestCase(
        test_id="TC-20",
        category="Boundary (Ngoài miền SGK Toán)",
        claim="Độ tuổi kết hôn đối với nam là từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên theo Luật Hôn nhân và gia đình.",
        expected_verdict="ABSTAIN",  # OUT_OF_SCOPE or INSUFFICIENT_EVIDENCE
        description="Quy định pháp lý ngoài SGK Toán"
    ),
]


def run_qa_suite(mode: str = "direct"):
    print("=" * 80)
    print(f"   AUTOMATED PROFESSIONAL QA TEST SUITE: CURRICULUM VERIFIER (CGV) [{mode.upper()} MODE]")
    if mode == "http":
        print(f"   Target Endpoint: {API_URL}")
    else:
        print(f"   Target Engine: Direct In-Process TextbookVerifier (latest code)")
    print(f"   Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    results = []
    latencies = []

    passed_count = 0
    failed_count = 0

    direct_verifier = None
    if mode == "direct":
        _dir = os.path.dirname(os.path.abspath(__file__))
        _edge = os.path.normpath(os.path.join(_dir, "..", "2_Local_Edge_Node"))
        if _edge not in sys.path:
            sys.path.insert(0, _edge)
            sys.path.insert(0, os.path.join(_edge, "nlp_engine"))
        from nlp_engine.textbook_verifier import TextbookVerifier
        from configs.config import DB_FILE
        db_path = os.path.normpath(os.path.join(_edge, DB_FILE))
        direct_verifier = TextbookVerifier(db_path)

    for idx, tc in enumerate(TEST_CASES, 1):
        t_start = time.perf_counter()
        if mode == "direct":
            try:
                res = direct_verifier.verify(tc.claim)
                latency_ms = (time.perf_counter() - t_start) * 1000
                latencies.append(latency_ms)
                actual_verdict = res.verdict
                confidence = res.confidence_percent
                explanation = res.explanation
                num_sources = len(res.matches_used)
                top_source = res.matches_used[0].evidence.extra.get("textbook_name", "N/A") if res.matches_used else "N/A"
            except Exception as e:
                latency_ms = (time.perf_counter() - t_start) * 1000
                actual_verdict = f"EXCEPTION: {str(e)[:30]}"
                confidence = 0.0
                explanation = str(e)
                num_sources = 0
                top_source = "EXCEPTION"
        else:
            payload = {
                "prompt": "QA Benchmark Execution",
                "response": tc.claim,
                "force_domain": "textbook"
            }
            try:
                resp = requests.post(API_URL, json=payload, timeout=20)
                latency_ms = (time.perf_counter() - t_start) * 1000
                latencies.append(latency_ms)

                if resp.status_code == 200:
                    data = resp.json()
                    actual_verdict = data.get("verdict", "UNKNOWN")
                    confidence = data.get("confidence_percent", 0.0)
                    explanation = data.get("explanation", "")
                    sources = data.get("sources", [])
                    num_sources = len(sources)
                    top_source = sources[0].get("textbook_name") or sources[0].get("name") if sources else "N/A"
                else:
                    actual_verdict = f"HTTP_{resp.status_code}"
                    confidence = 0.0
                    explanation = resp.text
                    num_sources = 0
                    top_source = "ERROR"
            except Exception as e:
                latency_ms = (time.perf_counter() - t_start) * 1000
                actual_verdict = f"EXCEPTION: {str(e)[:30]}"
                confidence = 0.0
                explanation = str(e)
                num_sources = 0
                top_source = "EXCEPTION"

        # Check pass/fail logic
        if tc.expected_verdict == "ABSTAIN":
            passed = actual_verdict in ("OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE")
        else:
            passed = (actual_verdict == tc.expected_verdict)

        if passed:
            passed_count += 1
            status_tag = "PASS"
        else:
            failed_count += 1
            status_tag = "FAIL"

        results.append({
            "test_id": tc.test_id,
            "category": tc.category,
            "claim": tc.claim,
            "expected": tc.expected_verdict,
            "actual": actual_verdict,
            "passed": passed,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "num_sources": num_sources,
            "top_source": top_source,
            "explanation": explanation
        })

        print(f"[{status_tag}] {tc.test_id} | {tc.category:30s} | Exp: {tc.expected_verdict:16s} | Act: {actual_verdict:16s} | Conf: {confidence:5.1f}% | Lat: {latency_ms:6.1f}ms")

    # -------------------------------------------------------------------------
    # METRICS SUMMARY
    # -------------------------------------------------------------------------
    total_tests = len(TEST_CASES)
    pass_rate = (passed_count / total_tests) * 100
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0

    print("\n" + "=" * 80)
    print("   QA TEST EXECUTION SUMMARY REPORT")
    print("=" * 80)
    print(f"Total Test Cases:       {total_tests}")
    print(f"Passed:                 {passed_count} ({pass_rate:.1f}%)")
    print(f"Failed:                 {failed_count} ({100 - pass_rate:.1f}%)")
    print(f"Average Latency:        {avg_latency:.1f} ms")
    print(f"P95 Latency:            {p95_latency:.1f} ms")
    print("=" * 80)

    # Save detailed JSON report
    report_path = os.path.join(os.path.dirname(__file__), "..", "thesis_output", "qa_test_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "summary": {
                "total": total_tests,
                "passed": passed_count,
                "failed": failed_count,
                "pass_rate_percent": pass_rate,
                "avg_latency_ms": avg_latency,
                "p95_latency_ms": p95_latency
            },
            "test_cases": results
        }, f, ensure_ascii=False, indent=2)

    print(f"Detailed JSON report saved to: {report_path}")
    return results, pass_rate


if __name__ == "__main__":
    mode_arg = "http" if "--http" in sys.argv else "direct"
    run_qa_suite(mode_arg)
