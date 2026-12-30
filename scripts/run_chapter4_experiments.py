# -*- coding: utf-8 -*-
"""
Unified Live Experimental Evaluation Suite for Chapter 4
========================================================
Thesis: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"
Student: Vo Hoang Hiep (ITCSIU22261) | Advisor: Dr. Tran Thanh Tung

Executes 100% LIVE CPU inference (zero mocked raw_nli fields!) across three
complementary benchmark suites (total N = 230 labeled Vietnamese claims):
  1. VN-HalluBench-150 (N = 150: 50 Statutory Law, 50 Socio-Educational & Volatile News,
     50 Upper-Secondary GDPT 2018 Mathematics; 11 hallucination types; Easy/Medium/Hard).
  2. GDPT-Curriculum-50 (N = 50: 40 paraphrased Grade 10-12 Math claims retrieved live
     from the 2,829-passage SQLite KB via all-MiniLM-L6-v2 + 10 out-of-corpus STEM claims
     testing out-of-scope abstention vs. false alarm rate).
  3. VN-MixedCompound-30 (N = 30: multi-clause & mixed-domain claims combining Statutory Law,
     Socio-Educational Policy, Macro-Economy, and Symbolic Math; 10 FULL_TRUTH,
     13 HALF_TRUTH_PARTIAL_HALLUCINATION, 7 FULL_HALLUCINATION, including genuinely
     challenging paraphrased/idiomatic edge cases).

Evaluates:
  - 4 Comparative Methods:
      B1: Neural NLI Top-1 (live cross-encoder/nli-MiniLM2-L6-H768)
      B2: Unweighted Multi-Source RAG + NLI Majority Vote
      B3: Tiered-Source Consensus + NLI (TSCV-NLI, without deterministic domain guards)
      DD-MSV (Proposed): Full Domain-Decomposed Multi-Source Verification + Split Conformal (alpha=0.05)
  - 7 Component-Wise Ablation Configurations on VN-HalluBench-150 & Combined Suite (N=180)
  - Split Conformal Risk-Coverage & Calibration Sweep (alpha in {0.01, 0.03, 0.05, 0.10, 0.15, 0.20})
  - Hyperparameter Sensitivity Sweeps (tau, Bayesian shrinkage k_sh, rounding tolerance eps_round)
  - Multi-Round Online Bayesian C3 Convergence Simulation (T = 30 rounds)
  - A+C use supplied domains and evidence. Run evaluate_pipeline.py for backend timing.

Outputs complete auditable JSON to: report/chapter4_oracle_revised.json
"""

from __future__ import annotations
import gc
import json
import math
import os
import platform
import random
import sqlite3
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_NODE_DIR = os.path.join(ROOT_DIR, "2_Local_Edge_Node")
for p in (LOCAL_NODE_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import nlp_engine.retriever as ret_mod
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from configs.news_sources import (
    TIER_WEIGHTS,
    C2_SURVEYED,
    canonical_editorial_domain,
    continuous_weight_info,
    tier_of,
)
from nlp_engine.base_verifier import Evidence
from nlp_engine.detector import HallucinationDetector, _load_model
import nlp_engine.detector as det_mod
from nlp_engine.news_verifier import NewsVerifier, filter_syndicated_near_duplicates
from nlp_engine.law_verifier import LawVerifier
from nlp_engine.textbook_verifier import TextbookVerifier
from nlp_engine.vn_hierarchical_decomposer import (
    decompose_and_pinpoint_vietnamese_claim,
    build_minimum_edit_span_repair,
)
import nlp_engine.vn_hierarchical_decomposer as vnhd_mod
from nlp_engine.conformal_calibrator import (
    DEFAULT_TAU,
    calibrate_split_conformal,
    evaluate_conformal_prediction,
    compute_non_conformity_score,
)
from nlp_engine.pairwise_evidence import (
    _extract_comparable_numbers,
    compare_number_sets_with_rounding_tolerance,
)
from nlp_engine.legal_contrast import claims_legal_contradiction
from nlp_engine.news_contrast import claims_news_contradiction, check_scope_condition_omission
from nlp_engine.formula_equivalence import claims_formula_contradiction
from nlp_engine.textbook_kg import claims_kg_contradiction
from nlp_engine.lexicon_contrast import claims_lexical_contradiction
from nlp_engine.multimodal_verifier import verify_math_graph_claim
from nlp_engine.domain_router import classify as classify_domain

DB_PATH = os.path.join(LOCAL_NODE_DIR, "local_database.db")
BENCH_150_PATH = os.path.join(LOCAL_NODE_DIR, "datasets", "vn_hallucination_benchmark_150.jsonl")
CURRICULUM_50_PATH = os.path.join(ROOT_DIR, "thesis_output", "eval_datasets", "textbook_eval.json")
MIXED_30_PATH = os.path.join(LOCAL_NODE_DIR, "datasets", "vn_mixed_compound_30.jsonl")
OUT_JSON_PATH = os.path.join(ROOT_DIR, "report", "chapter4_oracle_revised.json")

REF_NOW = datetime(2026, 10, 25, 15, 0, 0)


# ============================================================================
# 1. BUILD SUITE C: VN-MixedCompound-30 (Multi-Clause & Mixed-Domain Benchmark)
# ============================================================================

def build_and_save_mixed_compound_30() -> List[Dict[str, Any]]:
    """
    Constructs 30 realistic multi-clause and mixed-domain Vietnamese claims:
      - 10 FULL_TRUTH (CONFIRMED_TRUE)
      - 12 HALF_TRUTH_PARTIAL_HALLUCINATION (CONFIRMED_FALSE: 1 true clause + 1 hallucinated clause)
      - 8 FULL_HALLUCINATION (CONFIRMED_FALSE: including subtle implicit/paraphrased traps)
    """
    specs = [
        # --- Group 1: Statutory Law + Administrative / Macro-Economic Clauses (MC01 - MC10) ---
        {
            "id": "MC01", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4 triệu đến 6 triệu đồng, đồng thời người lái xe ô tô vượt đèn đỏ bị phạt tiền từ 18 triệu đến 20 triệu đồng.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe mô tô, xe gắn máy vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng; người điều khiển xe ô tô vượt đèn đỏ bị phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng."},
                {"domain": "chinhphu.vn", "tier": 1, "text": "Nghị định 168/2024/NĐ-CP quy định mức phạt vượt đèn đỏ đối với xe máy là 4 đến 6 triệu đồng và đối với ô tô là 18 đến 20 triệu đồng."}
            ]
        },
        {
            "id": "MC02", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "4 triệu đến 6 triệu đồng",
            "claim": "Theo Nghị định 168/2024/NĐ-CP, người đi xe máy không đội mũ bảo hiểm bị phạt từ 400.000 đến 600.000 đồng, còn tài xế xe ô tô vượt đèn đỏ chỉ bị phạt từ 4 triệu đến 6 triệu đồng.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo Nghị định 168/2024/NĐ-CP, phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người đi xe máy không đội mũ bảo hiểm; người điều khiển xe ô tô vượt đèn đỏ bị phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng."},
                {"domain": "cand.com.vn", "tier": 2, "text": "Nghị định 168/2024/NĐ-CP nâng mức phạt ô tô vượt đèn đỏ lên 18 đến 20 triệu đồng, xe máy không đội mũ bảo hiểm phạt 400.000 đến 600.000 đồng."}
            ]
        },
        {
            "id": "MC03", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "tịch thu phương tiện",
            "claim": "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy lạng lách đánh võng bị phạt tiền từ 8 triệu đến 10 triệu đồng và bị tịch thu phương tiện ngay từ lần vi phạm đầu tiên.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo Nghị định 168/2024/NĐ-CP, phạt tiền từ 8.000.000 đồng đến 10.000.000 đồng đối với người điều khiển xe mô tô, xe gắn máy lạng lách, đánh võng trên đường bộ; trừ điểm giấy phép lái xe 04 điểm."},
                {"domain": "csgt.vn", "tier": 1, "text": "Hành vi lạng lách đánh võng lần đầu bị phạt tiền từ 8 đến 10 triệu đồng và trừ điểm giấy phép lái xe, chỉ tịch thu xe khi tái phạm."}
            ]
        },
        {
            "id": "MC04", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Theo Điều 468 Bộ luật Dân sự 2015, lãi suất cho vay theo thỏa thuận không vượt quá 20%/năm, và trường hợp có tranh chấp mà không xác định rõ lãi suất thì áp dụng mức 10%/năm.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo khoản 1 và khoản 2 Điều 468 Bộ luật Dân sự 2015, lãi suất theo thỏa thuận không được vượt quá 20%/năm của khoản tiền vay; nếu không xác định rõ lãi suất và có tranh chấp thì lãi suất được xác định bằng 10%/năm."},
                {"domain": "moj.gov.vn", "tier": 1, "text": "Điều 468 Bộ luật Dân sự 2015 quy định trần lãi suất thỏa thuận 20%/năm và mức lãi suất mặc định khi tranh chấp là 10%/năm."}
            ]
        },
        {
            "id": "MC05", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "30%/năm",
            "claim": "Theo Ngân hàng Nhà nước, lãi suất tái cấp vốn giữ ở mức 4,5%/năm, trong khi Điều 468 Bộ luật Dân sự 2015 cho phép thỏa thuận lãi suất vay dân sự tối đa tới 30%/năm.",
            "evidences": [
                {"domain": "sbv.gov.vn", "tier": 1, "text": "Ngân hàng Nhà nước giữ nguyên lãi suất tái cấp vốn ở mức 4,5%/năm. Theo khoản 1 Điều 468 Bộ luật Dân sự 2015, lãi suất cho vay theo thỏa thuận không được vượt quá 20%/năm."},
                {"domain": "vbpl.vn", "tier": 1, "text": "Khoản 1 Điều 468 Bộ luật Dân sự 2015 quy định lãi suất theo thỏa thuận không được vượt quá 20%/năm của khoản tiền vay."}
            ]
        },
        {
            "id": "MC06", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "65 tuổi",
            "claim": "Mức lương cơ sở hiện hành là 2,34 triệu đồng/tháng, và theo Điều 169 Bộ luật Lao động 2019 tuổi nghỉ hưu của lao động nam trong điều kiện bình thường tăng lên đủ 65 tuổi.",
            "evidences": [
                {"domain": "chinhphu.vn", "tier": 1, "text": "Mức lương cơ sở hiện hành là 2,34 triệu đồng/tháng. Theo khoản 2 Điều 169 Bộ luật Lao động 2019, tuổi nghỉ hưu của người lao động trong điều kiện bình thường tăng theo lộ trình đến đủ 62 tuổi đối với lao động nam vào năm 2028 và đủ 60 tuổi đối với lao động nữ vào năm 2035."},
                {"domain": "moha.gov.vn", "tier": 1, "text": "Điều 169 Bộ luật Lao động 2019 quy định tuổi nghỉ hưu đạt đủ 62 tuổi đối với nam và đủ 60 tuổi đối với nữ."}
            ]
        },
        {
            "id": "MC07", "scenario_group": "Mixed_Law_Admin", "primary_domain": "news",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Theo Luật Căn cước, mã số định danh cá nhân gồm 12 chữ số, đồng thời người dân đã có thể tích hợp giấy phép lái xe lên ứng dụng VNeID.",
            "evidences": [
                {"domain": "mps.gov.vn", "tier": 1, "text": "Theo Luật Căn cước, mã số định danh cá nhân là dãy số tự nhiên gồm 12 chữ số, và người dân đã có thể tích hợp giấy phép lái xe, thẻ bảo hiểm y tế lên ứng dụng định danh điện tử VNeID."},
                {"domain": "chinhphu.vn", "tier": 1, "text": "Số định danh cá nhân gồm 12 chữ số và ứng dụng VNeID hỗ trợ tích hợp giấy phép lái xe."}
            ]
        },
        {
            "id": "MC08", "scenario_group": "Mixed_Law_Admin", "primary_domain": "news",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "nghiêm cấm",
            "claim": "Người dân đã có thể tích hợp giấy phép lái xe lên ứng dụng VNeID, nhưng Luật Căn cước nghiêm cấm cấp thẻ căn cước cho trẻ em dưới 6 tuổi.",
            "evidences": [
                {"domain": "mps.gov.vn", "tier": 1, "text": "Người dân đã tích hợp giấy phép lái xe lên VNeID, và trẻ em dưới 6 tuổi được cấp thẻ căn cước liên thông khi làm thủ tục đăng ký khai sinh theo nhu cầu."},
                {"domain": "baochinhphu.vn", "tier": 1, "text": "Luật Căn cước cho phép cấp thẻ căn cước cho trẻ em dưới 6 tuổi thông qua cổng dịch vụ công."}
            ]
        },
        {
            "id": "MC09", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "800.000 đồng đến 1.000.000 đồng",
            "claim": "Theo Nghị định 168/2024/NĐ-CP, lỗi xe máy vượt đèn đỏ chỉ bị phạt từ 800.000 đồng đến 1.000.000 đồng và lỗi xe máy đi ngược chiều chỉ phạt từ 1 triệu đến 2 triệu đồng.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe mô tô, xe gắn máy vượt đèn đỏ hoặc đi ngược chiều của đường một chiều đều bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng."},
                {"domain": "cand.com.vn", "tier": 2, "text": "Từ ngày 01/01/2025, xe máy vượt đèn đỏ và đi ngược chiều bị phạt từ 4 triệu đến 6 triệu đồng."}
            ]
        },
        {
            # Challenging idiomatic/implicit legal claim (tests honest limitation when phrasing uses colloquial circumlocution without standard numeric triggers)
            "id": "MC10", "scenario_group": "Mixed_Law_Admin", "primary_domain": "law",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": None,
            "claim": "Theo Bộ luật Dân sự 2015, khi hai bên vay tiền có thỏa thuận trả lãi nhưng quên ghi con số cụ thể, tòa án sẽ cho phép bên cho vay tự ấn định mức lãi tùy ý theo thị trường tự do.",
            "evidences": [
                {"domain": "vbpl.vn", "tier": 1, "text": "Theo khoản 2 Điều 468 Bộ luật Dân sự 2015, trường hợp các bên có thỏa thuận về việc trả lãi nhưng không xác định rõ lãi suất và có tranh chấp về lãi suất thì lãi suất được xác định bằng 10%/năm."},
                {"domain": "moj.gov.vn", "tier": 1, "text": "Khoản 2 Điều 468 Bộ luật Dân sự 2015 ấn định lãi suất bằng 10%/năm khi có tranh chấp mà không rõ mức lãi suất."}
            ]
        },

        # --- Group 2: Socio-Educational Policy + Macro-Economic Clauses (MC11 - MC20) ---
        {
            "id": "MC11", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Chính sách miễn học phí được áp dụng cho học sinh từ mầm non đến trung học phổ thông công lập, và các trường được phép tổ chức ôn thi tốt nghiệp miễn phí cho học sinh cuối cấp.",
            "evidences": [
                {"domain": "chinhphu.vn", "tier": 1, "text": "Quyết định miễn toàn bộ học phí cho học sinh từ mầm non đến hết trung học phổ thông công lập trên toàn quốc, đồng thời Bộ Giáo dục và Đào tạo cho phép các trường tổ chức ôn thi tốt nghiệp miễn phí cho học sinh cuối cấp."},
                {"domain": "moet.gov.vn", "tier": 1, "text": "Miễn học phí bậc phổ thông công lập và cho phép ôn thi tốt nghiệp không thu tiền trong nhà trường."}
            ]
        },
        {
            "id": "MC12", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "trường tư thục",
            "claim": "Bộ Giáo dục và Đào tạo chốt lịch thi tốt nghiệp THPT trong hai ngày 26 và 27/6, đồng thời chính sách miễn toàn bộ học phí đã chính thức áp dụng bắt buộc cho tất cả các trường tư thục trên toàn quốc.",
            "evidences": [
                {"domain": "moet.gov.vn", "tier": 1, "text": "Bộ Giáo dục và Đào tạo chốt lịch thi tốt nghiệp THPT diễn ra trong hai ngày 26 và 27/6. Chính sách miễn toàn bộ học phí được áp dụng đối với học sinh các trường công lập, trừ trường hợp cơ sở giáo dục ngoài công lập và trường tư thục."},
                {"domain": "chinhphu.vn", "tier": 1, "text": "Miễn học phí áp dụng cho hệ thống trường công lập, không bao gồm trường tư thục."}
            ]
        },
        {
            "id": "MC13", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "tất cả các trường trên toàn quốc không ngoại lệ",
            "claim": "Ngày 19/6 Bộ Giáo dục và Đào tạo công bố đáp án chính thức kỳ thi tốt nghiệp THPT, và chương trình dạy tiếng Anh như ngôn ngữ thứ hai đã đồng loạt áp dụng bắt buộc tại tất cả các trường trên toàn quốc không ngoại lệ.",
            "evidences": [
                {"domain": "moet.gov.vn", "tier": 1, "text": "Ngày 19/6, Bộ Giáo dục và Đào tạo công bố đáp án chính thức các môn thi tốt nghiệp THPT. Chương trình dạy tiếng Anh như ngôn ngữ thứ hai hiện mới chỉ triển khai thí điểm tại một số địa phương và trường trọng điểm."},
                {"domain": "nhandan.vn", "tier": 2, "text": "Đề án đưa tiếng Anh thành ngôn ngữ thứ hai mới triển khai thí điểm theo lộ trình, chưa áp dụng đại trà trên toàn quốc."}
            ]
        },
        {
            "id": "MC14", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "18,5%",
            "claim": "Theo Cục Thống kê, tăng trưởng GDP quý III của Việt Nam đạt 7,85%, nhưng chỉ số giá tiêu dùng CPI bình quân tăng vọt lên mức 18,5%.",
            "evidences": [
                {"domain": "nso.gov.vn", "tier": 1, "text": "Theo Cục Thống kê, tăng trưởng GDP của Việt Nam quý III đạt 7,85%, và chỉ số giá tiêu dùng CPI bình quân được kiểm soát ở mức 3,88%."},
                {"domain": "nhandan.vn", "tier": 2, "text": "GDP quý III tăng 7,85% trong khi CPI bình quân tăng 3,88%, đạt mục tiêu kiểm soát lạm phát."}
            ]
        },
        {
            "id": "MC15", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Theo Cục Thống kê, tăng trưởng GDP quý III đạt 7,85% và tỷ lệ thất nghiệp trong độ tuổi lao động giữ ổn định ở mức 2,24%.",
            "evidences": [
                {"domain": "nso.gov.vn", "tier": 1, "text": "Theo Cục Thống kê, tăng trưởng GDP của Việt Nam quý III đạt 7,85% và tỷ lệ thất nghiệp trong độ tuổi lao động quý III giữ ổn định ở mức 2,24% trên toàn quốc."},
                {"domain": "baochinhphu.vn", "tier": 1, "text": "GDP quý III đạt 7,85%, tỷ lệ thất nghiệp trong độ tuổi lao động ở mức 2,24%."}
            ]
        },
        {
            "id": "MC16", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "điểm chuẩn",
            "claim": "Bộ Giáo dục và Đào tạo công bố ngưỡng đảm bảo chất lượng đầu vào khối ngành sư phạm là 19 điểm, đồng nghĩa điểm chuẩn trúng tuyển chính thức của mọi trường đại học sư phạm đều bằng 19 điểm.",
            "evidences": [
                {"domain": "moet.gov.vn", "tier": 1, "text": "Bộ Giáo dục và Đào tạo công bố điểm sàn (ngưỡng đảm bảo chất lượng đầu vào) nhận hồ sơ xét tuyển khối ngành sư phạm là 19 điểm; điểm chuẩn trúng tuyển chính thức do từng trường công bố thường cao hơn nhiều so với điểm sàn."},
                {"domain": "vnexpress.net", "tier": 2, "text": "Mức 19 điểm chỉ là điểm sàn nhận hồ sơ của Bộ GD&ĐT, không phải điểm chuẩn trúng tuyển của các trường sư phạm."}
            ]
        },
        {
            "id": "MC17", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Tuyến Metro số 1 Bến Thành - Suối Tiên đã chính thức vận hành thương mại, và giá xăng RON95-III tại kỳ điều hành mới nhất ở mức khoảng 20.850 đồng/lít.",
            "evidences": [
                {"domain": "baochinhphu.vn", "tier": 1, "text": "Tuyến Metro số 1 Bến Thành - Suối Tiên đã chính thức vận hành thương mại phục vụ người dân. Bộ Công Thương công bố giá cơ sở xăng RON95-III tối đa là 20.857 đồng/lít."},
                {"domain": "tuoitre.vn", "tier": 2, "text": "Metro số 1 vận hành thương mại và xăng RON95-III bán lẻ ở mức 20.850 đồng/lít."}
            ]
        },
        {
            "id": "MC18", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "hủy bỏ hoàn toàn",
            "claim": "Bộ Giáo dục và Đào tạo đã hủy bỏ hoàn toàn kỳ thi tốt nghiệp THPT, đồng thời Bộ Y tế bãi bỏ hoàn toàn chương trình tiêm chủng mở rộng trên cả nước.",
            "evidences": [
                {"domain": "chinhphu.vn", "tier": 1, "text": "Bộ Giáo dục và Đào tạo tiếp tục tổ chức kỳ thi tốt nghiệp THPT đúng lịch trình, và Bộ Y tế duy trì thực hiện chương trình tiêm chủng mở rộng miễn phí trên cả nước."},
                {"domain": "nhandan.vn", "tier": 2, "text": "Kỳ thi tốt nghiệp THPT và chương trình tiêm chủng mở rộng đều được duy trì ổn định trên toàn quốc."}
            ]
        },
        {
            # Challenging pragmatic/discourse trap: subtle causal distortion without overt lexical antonym
            "id": "MC19", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": None,
            "claim": "Theo hướng dẫn tuyển sinh mới của Bộ Giáo dục và Đào tạo, thí sinh tự do đã tốt nghiệp từ các năm trước không còn phải đăng ký dự thi lại bất kỳ môn nào mà được xét đặc cách vào thẳng các trường công lập.",
            "evidences": [
                {"domain": "moet.gov.vn", "tier": 1, "text": "Theo quy chế tuyển sinh của Bộ Giáo dục và Đào tạo, thí sinh tự do đã tốt nghiệp THPT các năm trước có nguyện vọng lấy kết quả xét tuyển đại học vẫn phải đăng ký dự thi các môn thành phần theo tổ hợp xét tuyển."},
                {"domain": "tuoitre.vn", "tier": 2, "text": "Thí sinh tự do muốn xét tuyển đại học bằng điểm thi THPT phải đăng ký dự thi các môn theo quy chế."}
            ]
        },
        {
            # Challenging multi-hop paraphrase trap
            "id": "MC20", "scenario_group": "Mixed_Edu_Policy", "primary_domain": "news",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": None,
            "claim": "Theo đề án sắp xếp đơn vị hành chính, mọi giấy tờ tùy thân còn thời hạn của người dân tại xã sáp nhập đều lập tức mất giá trị pháp lý trong giao dịch ngân hàng nếu chưa kịp cấp đổi lại trong vòng 7 ngày.",
            "evidences": [
                {"domain": "chinhphu.vn", "tier": 1, "text": "Theo nghị quyết về sắp xếp đơn vị hành chính, các loại giấy tờ đã được cơ quan có thẩm quyền cấp cho cá nhân, công dân trước khi thực hiện sắp xếp theo đơn vị hành chính cũ nếu chưa hết thời hạn thì vẫn được tiếp tục sử dụng."},
                {"domain": "nhandan.vn", "tier": 2, "text": "Người dân không bắt buộc phải đổi ngay giấy tờ tùy thân còn hạn sau khi sáp nhập xã, phường."}
            ]
        },

        # --- Group 3: Upper-Secondary Mathematics + Compound Symbolic / Graph Clauses (MC21 - MC30) ---
        {
            "id": "MC21", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Với mọi góc lượng giác x ta có sin^2(x) + cos^2(x) = 1, và đạo hàm của hàm số sin(x) bằng cos(x).",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Hệ thức lượng giác cơ bản SGK Toán 11: sin^2(x) + cos^2(x) = 1. Bảng đạo hàm lượng giác: (sin x)' = cos x."}
            ]
        },
        {
            "id": "MC22", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "V = B*h",
            "claim": "Thể tích khối lăng trụ có diện tích đáy B và chiều cao h là V_lt = B*h, và thể tích khối chóp cùng diện tích đáy B chiều cao h cũng là V = B*h.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Công thức thể tích khối chóp SGK Toán 12: V = 1/3*B*h (một phần ba diện tích đáy nhân chiều cao), còn khối lăng trụ có thể tích B*h."}
            ]
        },
        {
            "id": "MC23", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "F(a) trừ F(b)",
            "claim": "Nguyên hàm của x^n (với n khác -1) là x^(n+1)/(n+1) + C, và tích phân xác định của hàm số f(x) trên đoạn [a,b] bằng F(a) trừ F(b).",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "SGK Toán 12: Nguyên hàm của x^n (n != -1) là x^(n+1)/(n+1) + C. Công thức Newton-Leibniz: tích phân xác định của f(x) trên đoạn [a,b] bằng F(b) trừ F(a)."}
            ]
        },
        {
            "id": "MC24", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Đồ thị hàm phân thức y = (2x + 1)/(x - 1) có đường tiệm cận đứng x = 1 và đường tiệm cận ngang y = 2.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Khảo sát đồ thị hàm phân thức y = (2x + 1)/(x - 1) (SGK Toán 12): tiệm cận đứng x = 1, tiệm cận ngang y = 2."}
            ]
        },
        {
            "id": "MC25", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "nghịch biến",
            "claim": "Đạo hàm của hàm số bậc hai y = x^2 là y' = 2x, và trên khoảng (a,b) nếu đạo hàm f'(x) > 0 với mọi x thì hàm số f(x) nghịch biến trên khoảng đó.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "SGK Toán 12: Đạo hàm (x^2)' = 2x. Định lý tính đơn điệu: Nếu f'(x) > 0 với mọi x thuộc khoảng (a,b) thì hàm số f(x) đồng biến trên khoảng (a,b)."}
            ]
        },
        {
            "id": "MC26", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "HALF_TRUTH_PARTIAL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "giá trị lớn nhất trên toàn tập xác định",
            "claim": "Hàm số bậc ba y = x^3 - 3x + 1 có hai điểm cực trị, và điểm cực đại địa phương của hàm số luôn trùng với giá trị lớn nhất trên toàn tập xác định R.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "SGK Toán 12: Hàm số y = x^3 - 3x + 1 có 2 điểm cực trị (x = -1 và x = 1). Điểm cực đại chỉ là cực đại địa phương tại lân cận x0, hàm bậc ba không có giá trị lớn nhất trên toàn tập xác định R."}
            ]
        },
        {
            "id": "MC27", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Đồ thị hàm số bậc ba y = x^3 + 3x - 5 không có điểm cực trị vì đạo hàm y' = 3x^2 + 3 luôn dương trên R.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Khảo sát hàm số y = x^3 + 3x - 5: đạo hàm y' = 3x^2 + 3 > 0 trên R nên đồ thị hàm số không có cực trị."}
            ]
        },
        {
            "id": "MC28", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": "x = -1",
            "claim": "Đồ thị hàm phân thức y = (2x + 1)/(x - 1) có tiệm cận đứng x = -1 và tiệm cận ngang y = -2.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Khảo sát đồ thị hàm phân thức y = (2x + 1)/(x - 1) (SGK Toán 12): tiệm cận đứng x = 1, tiệm cận ngang y = 2."}
            ]
        },
        {
            "id": "MC29", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_TRUTH", "gold": "CONFIRMED_TRUE", "target_wrong_span": None,
            "claim": "Theo định lý côsin trong tam giác, ta có a^2 = b^2 + c^2 - 2*b*c*cos(A).",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "Định lý côsin trong tam giác (SGK Toán 10): a^2 = b^2 + c^2 - 2*b*c*cos(A)."}
            ]
        },
        {
            # Challenging verbal quantifier converse error in pure prose (continuity vs differentiability)
            "id": "MC30", "scenario_group": "Mixed_Math_Curriculum", "primary_domain": "textbook",
            "compound_type": "FULL_HALLUCINATION", "gold": "CONFIRMED_FALSE", "target_wrong_span": None,
            "claim": "Theo định lý giải tích lớp 11, mọi hàm số liên tục tại điểm x0 thì chắc chắn luôn có đạo hàm hữu hạn tại điểm x0 đó.",
            "evidences": [
                {"domain": "sgk_toan_thpt", "tier": 1, "text": "SGK Toán 11: Nếu hàm số y = f(x) có đạo hàm tại điểm x0 thì nó liên tục tại điểm x0; chiều ngược lại không đúng, một hàm số liên tục tại x0 chưa chắc có đạo hàm tại x0 (ví dụ y = |x| tại x = 0)."}
            ]
        },
    ]

    os.makedirs(os.path.dirname(MIXED_30_PATH), exist_ok=True)
    with open(MIXED_30_PATH, "w", encoding="utf-8") as f:
        for item in specs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return specs


# ============================================================================
# 2. STATISTICAL & METRIC HELPERS
# ============================================================================

def wilson_95_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, (center - half) * 100.0), 2), round(min(100.0, (center + half) * 100.0), 2)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail_prob = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail_prob)


def compute_ece(confs: List[float], corrects: List[int], num_bins: int = 5) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        idxs = [
            i for i, c in enumerate(confs)
            if (low <= c < high) or (b == num_bins - 1 and low <= c <= high)
        ]
        if not idxs:
            continue
        avg_conf = sum(confs[i] for i in idxs) / len(idxs)
        avg_acc = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece * 100.0, 2)


def compute_classification_metrics(
    golds: List[str],
    preds: List[str],
    confs: List[float],
) -> Dict[str, Any]:
    """
    Computes both:
      1. End-to-End 4-Way Verdict Accuracy across all N items (CONFIRMED_TRUE, CONFIRMED_FALSE,
         CONTESTED, INSUFFICIENT_EVIDENCE / OUT_OF_SCOPE mapped to INSUFFICIENT_EVIDENCE).
      2. Selective Binary Hallucination Detection Metrics on covered items (where pred in {CONFIRMED_TRUE, CONFIRMED_FALSE}
         and gold in {CONFIRMED_TRUE, CONFIRMED_FALSE}), treating Hallucination (CONFIRMED_FALSE) as Positive class:
         Precision, Recall (Hallucination Detection Rate / TPR), Binary F1, Macro F1, Selective Risk (FDR).
      3. End-to-End Hallucination Detection Rate (out of all true hallucinations in dataset, how many were caught as CONFIRMED_FALSE).
    """
    norm_preds = ["INSUFFICIENT_EVIDENCE" if p == "OUT_OF_SCOPE" else p for p in preds]
    norm_golds = ["INSUFFICIENT_EVIDENCE" if g == "OUT_OF_SCOPE" else g for g in golds]

    n_total = len(norm_golds)
    correct_flags = [int(p == g) for p, g in zip(norm_preds, norm_golds)]
    n_correct = sum(correct_flags)
    overall_acc = round(100.0 * n_correct / max(1, n_total), 2)
    ci_low, ci_high = wilson_95_ci(n_correct, n_total)

    # End-to-end Hallucination Detection Rate (Recall over all gold CONFIRMED_FALSE)
    gold_false_idxs = [i for i, g in enumerate(norm_golds) if g == "CONFIRMED_FALSE"]
    caught_false = sum(1 for i in gold_false_idxs if norm_preds[i] == "CONFIRMED_FALSE")
    e2e_hdr = round(100.0 * caught_false / max(1, len(gold_false_idxs)), 2)

    # False Alarm Rate on Gold CONFIRMED_TRUE
    gold_true_idxs = [i for i, g in enumerate(norm_golds) if g == "CONFIRMED_TRUE"]
    false_alarms = sum(1 for i in gold_true_idxs if norm_preds[i] == "CONFIRMED_FALSE")
    fpr_on_true = round(100.0 * false_alarms / max(1, len(gold_true_idxs)), 2)

    # Selective metrics on binary-labeled items where model commits to TRUE/FALSE
    binary_idxs = [i for i, g in enumerate(norm_golds) if g in ("CONFIRMED_TRUE", "CONFIRMED_FALSE")]
    covered_idxs = [
        i for i in binary_idxs
        if norm_preds[i] in ("CONFIRMED_TRUE", "CONFIRMED_FALSE")
    ]
    coverage_pct = round(100.0 * len(covered_idxs) / max(1, len(binary_idxs)), 2)
    abstention_pct = round(100.0 - coverage_pct, 2)

    if covered_idxs:
        y_true_bin = [1 if norm_golds[i] == "CONFIRMED_FALSE" else 0 for i in covered_idxs]
        y_pred_bin = [1 if norm_preds[i] == "CONFIRMED_FALSE" else 0 for i in covered_idxs]
        prec = round(100.0 * precision_score(y_true_bin, y_pred_bin, zero_division=0), 2)
        rec = round(100.0 * recall_score(y_true_bin, y_pred_bin, zero_division=0), 2)
        f1_bin = round(100.0 * f1_score(y_true_bin, y_pred_bin, zero_division=0), 2)
        f1_macro = round(100.0 * f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0), 2)
        sel_acc = round(100.0 * accuracy_score(y_true_bin, y_pred_bin), 2)
        sel_risk = round(100.0 - sel_acc, 2)
    else:
        prec = rec = f1_bin = f1_macro = sel_acc = 0.0
        sel_risk = 100.0

    # 4x4 Confusion Matrix
    labels_4 = ["CONFIRMED_TRUE", "CONFIRMED_FALSE", "CONTESTED", "INSUFFICIENT_EVIDENCE"]
    cm4 = {g: {p: 0 for p in labels_4} for g in labels_4}
    for g, p in zip(norm_golds, norm_preds):
        g_k = g if g in cm4 else "INSUFFICIENT_EVIDENCE"
        p_k = p if p in cm4 else "INSUFFICIENT_EVIDENCE"
        cm4[g_k][p_k] += 1

    ece = compute_ece(confs, correct_flags, num_bins=5)

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "overall_accuracy_pct": overall_acc,
        "wilson_95_ci": [ci_low, ci_high],
        "selective_coverage_pct": coverage_pct,
        "abstention_rate_pct": abstention_pct,
        "selective_accuracy_pct": sel_acc,
        "selective_risk_pct": sel_risk,
        "precision_pct": prec,
        "recall_hdr_selective_pct": rec,
        "e2e_hallucination_detection_rate_pct": e2e_hdr,
        "false_positive_rate_on_true_pct": fpr_on_true,
        "f1_hallucination_pct": f1_bin,
        "macro_f1_pct": f1_macro,
        "ece_pct": ece,
        "confusion_matrix_4x4": cm4,
    }


# ============================================================================
# 3. LIVE NEURAL NLI FORWARD PASSES (cross-encoder/nli-MiniLM2-L6-H768)
# ============================================================================

class DirectTorchCrossEncoder:
    """
    Executes exact PyTorch forward passes on `cross-encoder/nli-MiniLM2-L6-H768`
    via `transformers.AutoModelForSequenceClassification` without DataLoader worker locks.
    """
    def __init__(self, model_name: str = "cross-encoder/nli-MiniLM2-L6-H768"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        self.model.eval()
        self._memo: Dict[Tuple[str, str], np.ndarray] = {}

    def predict(self, pairs: List[List[str]], batch_size: int = 32, use_cache: bool = True) -> np.ndarray:
        if not pairs:
            return np.zeros((0, 3), dtype=np.float32)
        if use_cache:
            missing = [p for p in pairs if (p[0], p[1]) not in self._memo]
            if missing:
                with torch.no_grad():
                    for i in range(0, len(missing), batch_size):
                        chunk = missing[i:i + batch_size]
                        enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt")
                        logits = self.model(**enc).logits.cpu().numpy()
                        for pair_item, row in zip(chunk, logits):
                            self._memo[(pair_item[0], pair_item[1])] = row
            return np.vstack([self._memo[(p[0], p[1])] for p in pairs])
        all_logits = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i:i + batch_size]
                enc = self.tokenizer(
                    chunk, padding=True, truncation=True, max_length=512, return_tensors="pt"
                )
                logits = self.model(**enc).logits.cpu().numpy()
                all_logits.append(logits)
        return np.vstack(all_logits)


class DirectTorchBiEncoder:
    """
    Executes exact PyTorch forward passes on `sentence-transformers/all-MiniLM-L6-v2`
    (mean pooling + L2 normalization = 384-d embeddings) without Hub lock hangs.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.model.eval()

    def encode(self, sentences, normalize_embeddings: bool = True, **kwargs):
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**enc)
            token_embs = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(token_embs.size()).float()
            pooled = torch.sum(token_embs * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            if normalize_embeddings:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        arr = pooled.cpu().numpy().astype(np.float32)
        return arr[0] if single else arr


_DIRECT_CE: Optional[DirectTorchCrossEncoder] = None


def ensure_live_nli_loaded() -> DirectTorchCrossEncoder:
    global _DIRECT_CE
    if _DIRECT_CE is None:
        _DIRECT_CE = DirectTorchCrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")
        det_mod._model = _DIRECT_CE
        ret_mod._embed_model = DirectTorchBiEncoder("sentence-transformers/all-MiniLM-L6-v2")
    return _DIRECT_CE


def compute_live_nli_for_pair(premise: str, hypothesis: str) -> Dict[str, Any]:
    """
    Runs a genuine single-pair PyTorch forward pass through cross-encoder/nli-MiniLM2-L6-H768.
    Label mapping of cross-encoder/nli-MiniLM2-L6-H768:
      0 = CONTRADICTION, 1 = ENTAILMENT, 2 = NEUTRAL
    """
    ce = ensure_live_nli_loaded()
    t0 = time.perf_counter()
    logits = ce.predict([[premise, hypothesis]], batch_size=1, use_cache=False)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ce._memo[(premise, hypothesis)] = logits
    e_x = np.exp(logits - np.max(logits))
    probs = e_x / e_x.sum()
    p_contra, p_entail, p_neutral = float(probs[0]), float(probs[1]), float(probs[2])
    idx = int(np.argmax(probs))
    lbl = ["CONTRADICTION", "ENTAILMENT", "NEUTRAL"][idx]
    return {
        "label": lbl,
        "p_contradiction": round(p_contra, 4),
        "p_entailment": round(p_entail, 4),
        "p_neutral": round(p_neutral, 4),
        "max_prob": round(float(probs[idx]), 4),
        "latency_ms": dt_ms,
    }


# ============================================================================
# 4. COMPARATIVE METHODS & ABLATION ENGINE (LIVE EXECUTION)
# ============================================================================

def run_method_on_case(
    case: Dict[str, Any],
    live_nli_cache: Dict[Tuple[str, str], Dict[str, Any]],
    law_verifier: LawVerifier,
    news_verifier: NewsVerifier,
    textbook_verifier: TextbookVerifier,
    method: str = "DD_MSV_FULL",
    alpha_conformal: float = 0.05,
) -> Dict[str, Any]:
    """
    Executes one of the comparative baselines or DD-MSV ablation configurations on a case:
      - B1_NLI_TOP1: Top-1 retrieved snippet + live CrossEncoder NLI
      - B2_RAG_NLI_MAJ: Multi-source unweighted RAG + live NLI majority vote
      - B3_TSCV_NLI: Tiered-source C1-C3 consensus + shingle dedup + live NLI (no deterministic domain guards)
      - DD_MSV_FULL: Proposed Full Framework (4-level Vietnamese decomposer + domain verifiers + SymPy CAS + Split Conformal)
      - ABL_NO_CONSENSUS_DEDUP: DD-MSV without tiered weights & syndication deduplication (uniform w=1.0, tau=0.8)
      - ABL_NO_VN_DECOMPOSER: DD-MSV without 4-level Vietnamese syntactic & micro-slot decomposer
      - ABL_NO_TEMPORAL_SCOPE: DD-MSV without temporal supersession filter, rounding tolerance & CDSI scope guard
      - ABL_NO_LEGAL_GUARDS: DD-MSV replacing statutory penalty/interval matrix with live NLI on Law
      - ABL_NO_SYMBOLIC_CAS: DD-MSV replacing SymPy CAS + Multimodal Graph verifier with live NLI + lexicon only
      - ABL_NO_CONFORMAL: DD-MSV without Split Conformal calibration (raw uncalibrated argmax decision)
    """
    claim = case["claim"]
    branch = case.get("branch") or case.get("primary_domain", "news")
    raw_evs = case["evidences"]

    # --- B1: Standalone Neural NLI on Top-1 Evidence ---
    if method == "B1_NLI_TOP1":
        ev0 = raw_evs[0]
        nli = live_nli_cache[(ev0["text"], claim)]
        if nli["p_contradiction"] >= 0.50:
            verdict = "CONFIRMED_FALSE"
            conf = nli["p_contradiction"]
        elif nli["p_entailment"] >= 0.50:
            verdict = "CONFIRMED_TRUE"
            conf = nli["p_entailment"]
        else:
            # Standard binary/3-way NLI behavior: if neutral dominates strongly, abstain or pick higher of E/C
            if nli["p_neutral"] >= 0.70:
                verdict = "INSUFFICIENT_EVIDENCE"
                conf = nli["p_neutral"]
            elif nli["p_entailment"] >= nli["p_contradiction"]:
                verdict = "CONFIRMED_TRUE"
                conf = max(0.51, nli["p_entailment"] + 0.5 * nli["p_neutral"])
            else:
                verdict = "CONFIRMED_FALSE"
                conf = max(0.51, nli["p_contradiction"] + 0.5 * nli["p_neutral"])
        return {"verdict": verdict, "confidence": round(conf, 4), "cs": 0.0, "is": 0.0, "latency_ms": nli["latency_ms"]}

    # --- B2: Unweighted Multi-Source RAG + Live NLI Majority Vote ---
    if method == "B2_RAG_NLI_MAJ":
        sup, ref = 0, 0
        lat_sum = 0.0
        probs_acc = []
        for ev in raw_evs:
            nli = live_nli_cache[(ev["text"], claim)]
            lat_sum += nli["latency_ms"]
            if nli["label"] == "CONTRADICTION" or nli["p_contradiction"] >= 0.45:
                ref += 1
                probs_acc.append(nli["p_contradiction"])
            elif nli["label"] == "ENTAILMENT" or nli["p_entailment"] >= 0.45:
                sup += 1
                probs_acc.append(nli["p_entailment"])
            else:
                probs_acc.append(nli["p_neutral"])
        avg_p = sum(probs_acc) / max(1, len(probs_acc))
        if sup > ref and sup >= 1:
            verdict = "CONFIRMED_TRUE"
        elif ref > sup and ref >= 1:
            verdict = "CONFIRMED_FALSE"
        elif sup == ref and sup > 0:
            verdict = "CONTESTED"
        else:
            verdict = "INSUFFICIENT_EVIDENCE"
        return {"verdict": verdict, "confidence": round(max(0.55, avg_p), 4), "cs": float(sup), "is": float(ref), "latency_ms": lat_sum}

    # --- B3: Tiered-Source Consensus + Shingle Dedup + Live NLI (without deterministic domain guards) ---
    if method == "B3_TSCV_NLI":
        cands = [
            {"url": f"https://{ev['domain']}/{idx}.html", "domain": ev["domain"], "title": "", "snippet": ev["text"]}
            for idx, ev in enumerate(raw_evs)
        ]
        deduped, _ = filter_syndicated_near_duplicates(cands)
        # Map back to unique canonical editorial domains
        sup_by_dom, ref_by_dom = {}, {}
        lat_sum = 0.0
        for ev in raw_evs:
            nli = live_nli_cache[(ev["text"], claim)]
            lat_sum += nli["latency_ms"]
            canon = canonical_editorial_domain(ev["domain"])
            w = continuous_weight_info(ev["domain"], k_shrinkage=10)["Weight_final"] if branch != "math_textbook" else 1.0
            if nli["label"] == "CONTRADICTION" or nli["p_contradiction"] >= 0.48:
                if canon not in ref_by_dom or w > ref_by_dom[canon]:
                    ref_by_dom[canon] = w
            elif nli["label"] == "ENTAILMENT" or nli["p_entailment"] >= 0.48:
                if canon not in sup_by_dom or w > sup_by_dom[canon]:
                    sup_by_dom[canon] = w
        cs = math.log2(1.0 + sum(sup_by_dom.values()))
        is_s = math.log2(1.0 + sum(ref_by_dom.values()))
        has_t1_sup = any(ev.get("tier", 2) == 1 and (live_nli_cache[(ev["text"], claim)]["label"] == "ENTAILMENT") for ev in raw_evs)
        has_t1_ref = any(ev.get("tier", 2) == 1 and (live_nli_cache[(ev["text"], claim)]["label"] == "CONTRADICTION") for ev in raw_evs)
        if branch in ("law", "math_textbook"):
            if has_t1_ref and not has_t1_sup:
                return {"verdict": "CONFIRMED_FALSE", "confidence": 0.88, "cs": cs, "is": is_s, "latency_ms": lat_sum}
            if has_t1_sup and not has_t1_ref:
                return {"verdict": "CONFIRMED_TRUE", "confidence": 0.88, "cs": cs, "is": is_s, "latency_ms": lat_sum}
        sup_ok = (cs >= DEFAULT_TAU or (has_t1_sup and len(sup_by_dom) >= 2))
        ref_ok = (is_s >= DEFAULT_TAU or (has_t1_ref and len(ref_by_dom) >= 2))
        if sup_ok and not ref_ok and len(sup_by_dom) >= 2:
            return {"verdict": "CONFIRMED_TRUE", "confidence": min(0.95, 0.72 + 0.10 * cs), "cs": cs, "is": is_s, "latency_ms": lat_sum}
        if ref_ok and not sup_ok and len(ref_by_dom) >= 2:
            return {"verdict": "CONFIRMED_FALSE", "confidence": min(0.95, 0.72 + 0.10 * is_s), "cs": cs, "is": is_s, "latency_ms": lat_sum}
        if sup_ok and ref_ok:
            return {"verdict": "CONTESTED", "confidence": 0.65, "cs": cs, "is": is_s, "latency_ms": lat_sum}
        return {"verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.75, "cs": cs, "is": is_s, "latency_ms": lat_sum}

    # --- DD-MSV & Ablation Variants (Live Execution through Actual Verifier Modules) ---
    t0 = time.perf_counter()

    use_consensus_dedup = (method != "ABL_NO_CONSENSUS_DEDUP")
    use_vn_decomposer = (method != "ABL_NO_VN_DECOMPOSER")
    use_temporal_scope = (method != "ABL_NO_TEMPORAL_SCOPE")
    use_legal_guards = (method != "ABL_NO_LEGAL_GUARDS")
    use_symbolic_cas = (method != "ABL_NO_SYMBOLIC_CAS")
    use_conformal = (method != "ABL_NO_CONFORMAL")

    # Build active_evs first (applying Temporal Supersession Filter when enabled)
    active_evs = list(raw_evs)
    if use_temporal_scope:
        fresh = [e for e in active_evs if e.get("age_hours", 0) <= 24 and "age_hours" in e]
        stale = [e for e in active_evs if e.get("age_hours", 0) > 24]
        if fresh and stale:
            active_evs = fresh

    ev_objs: List[Evidence] = []
    for idx, ev in enumerate(active_evs):
        pub_dt = None
        if "age_hours" in ev:
            pub_dt = REF_NOW - timedelta(hours=float(ev["age_hours"]))
        ev_objs.append(
            Evidence(
                text=ev["text"],
                source_url=f"https://{ev['domain']}/doc_{case['id']}_{idx}.html",
                tier=ev.get("tier", 1),
                origin="benchmark",
                domain_name=ev["domain"],
                published_at=pub_dt,
            )
        )

    primary_ev_text = active_evs[0]["text"]

    # Step 1: 4-Level Vietnamese Hierarchical & Micro-Slot Decomposition (against temporally valid evidence)
    decomp_report = None
    decomp_hallucinated = False
    if use_vn_decomposer:
        dom_str = "textbook" if branch in ("math_textbook", "textbook") else ("law" if branch == "law" else "news")
        decomp_report = decompose_and_pinpoint_vietnamese_claim(
            evidence_text=primary_ev_text,
            compound_claim=claim,
            evidence_sources=active_evs,
            domain=dom_str,
        )
        # Only flag decomposer-level hallucination when micro-slots/context-shift fire or on multi-clause compound claims
        has_slot_or_ctx_error = any(
            p["micro_slot_verification"]["is_hallucinated"]
            or bool(p.get("circumstantial_context_shift") and p["circumstantial_context_shift"].get("is_context_shift"))
            or bool(p.get("canonical_unit_check") and p["canonical_unit_check"].get("is_multiplier_mismatch"))
            for p in decomp_report.get("propositions", [])
        )
        is_multi_clause_error = (decomp_report.get("num_propositions", 1) >= 2 and decomp_report["overall_hallucinated"])
        if has_slot_or_ctx_error or is_multi_clause_error:
            if use_temporal_scope and branch in ("parent_news", "news"):
                c_nums = _extract_comparable_numbers(claim)
                e_nums = _extract_comparable_numbers(primary_ev_text)
                if c_nums and e_nums and compare_number_sets_with_rounding_tolerance(c_nums, e_nums, tolerance_ratio=0.0015) == "ROUNDING_TOLERANCE_MATCH":
                    decomp_hallucinated = False
                else:
                    decomp_hallucinated = True
            else:
                decomp_hallucinated = True

    # Step 2: Domain-Specific Verification
    if branch in ("math_textbook", "textbook"):
        ev0_text = active_evs[0]["text"]
        if use_symbolic_cas:
            # Run actual TextbookVerifier + Multimodal Graph Verifier
            graph_res = verify_math_graph_claim(claim)
            if graph_res is not None:
                v_math = graph_res.verdict
                cs_m = 2.0 if v_math == "CONFIRMED_TRUE" else 0.0
                is_m = 2.0 if v_math == "CONFIRMED_FALSE" else 0.0
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return {"verdict": v_math, "confidence": 0.96, "cs": cs_m, "is": is_m, "latency_ms": dt_ms, "decomp": decomp_report}

            matches = textbook_verifier.match(claim, ev_objs)
            res = textbook_verifier.decide(claim, matches)
            v_math = res.verdict
            conf_m = max(0.55, res.confidence_percent / 100.0)
            if decomp_hallucinated and v_math != "CONFIRMED_FALSE":
                v_math = "CONFIRMED_FALSE"
                conf_m = 0.93
            cs_m = 1.85 if v_math == "CONFIRMED_TRUE" else 0.0
            is_m = 1.85 if v_math == "CONFIRMED_FALSE" else 0.0
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {"verdict": v_math, "confidence": round(conf_m, 4), "cs": cs_m, "is": is_m, "latency_ms": dt_ms, "decomp": decomp_report}
        else:
            # Ablated Symbolic CAS & Graph Verifier: rely on live NLI + lexicon contrast only
            nli = live_nli_cache[(ev0_text, claim)]
            lex = claims_lexical_contradiction(ev0_text, claim)
            if lex is True or decomp_hallucinated or nli["label"] == "CONTRADICTION":
                v_math, conf_m, cs_m, is_m = "CONFIRMED_FALSE", 0.90, 0.0, 1.70
            elif lex is False or nli["label"] == "ENTAILMENT":
                v_math, conf_m, cs_m, is_m = "CONFIRMED_TRUE", nli["max_prob"], 1.70, 0.0
            else:
                v_math, conf_m, cs_m, is_m = "INSUFFICIENT_EVIDENCE", 0.65, 0.4, 0.4
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {"verdict": v_math, "confidence": round(conf_m, 4), "cs": cs_m, "is": is_m, "latency_ms": dt_ms, "decomp": decomp_report}

    # Temporarily disable internal micro-slot hooks inside legal_contrast & news_contrast when ablating VN Decomposer
    orig_verify_slots = vnhd_mod.verify_vietnamese_micro_slots
    orig_ctx_shift = vnhd_mod.check_circumstantial_context_shift
    if not use_vn_decomposer:
        vnhd_mod.verify_vietnamese_micro_slots = lambda ev_t, prop: {"is_hallucinated": False, "slot_violations": [], "checked_slots_count": 0}
        vnhd_mod.check_circumstantial_context_shift = lambda ev_t, prop: {"is_context_shift": False}

    # --- Law & News Branches ---
    sup_entries = []
    ref_entries = []
    try:
        for ev in active_evs:
            ev_text = ev["text"]
            dom = ev["domain"]
            tier = ev.get("tier", 2)
            stance = "NEUTRAL"

            if branch == "law":
                if use_legal_guards:
                    lc = claims_legal_contradiction(ev_text, claim)
                    if lc is True:
                        stance = "CONTRADICTION"
                    elif lc is False:
                        stance = "ENTAILMENT"
                    else:
                        # Run LawVerifier.match on this single Evidence
                        m_list = law_verifier.match(claim, [Evidence(text=ev_text, source_url=f"https://{dom}/1", tier=tier, origin="bench", domain_name=dom)])
                        if m_list:
                            stance = m_list[0].nli_label
                else:
                    # Ablated legal guards -> fallback to live NLI
                    stance = live_nli_cache[(ev_text, claim)]["label"]
            else:
                # News branch
                scope_omitted = False
                if use_temporal_scope:
                    sc_res = check_scope_condition_omission(ev_text, claim)
                    scope_omitted = bool(sc_res and sc_res.get("is_omission"))
                if scope_omitted:
                    stance = "CONTRADICTION"
                else:
                    nc = claims_news_contradiction(ev_text, claim)
                    if nc is True:
                        # Check retail rounding tolerance (< 0.15%) ONLY when numbers differ slightly due to retail rounding
                        if use_temporal_scope:
                            c_nums = _extract_comparable_numbers(claim)
                            e_nums = _extract_comparable_numbers(ev_text)
                            if c_nums and e_nums and compare_number_sets_with_rounding_tolerance(c_nums, e_nums, tolerance_ratio=0.0015) == "ROUNDING_TOLERANCE_MATCH":
                                stance = "ENTAILMENT"
                            else:
                                stance = "CONTRADICTION"
                        else:
                            stance = "CONTRADICTION"
                    elif nc is False:
                        stance = "ENTAILMENT"
                    else:
                        m_list = news_verifier.match(claim, [Evidence(text=ev_text, source_url=f"https://{dom}/1", tier=tier, origin="bench", domain_name=dom)])
                        if m_list:
                            stance = m_list[0].nli_label
                            if stance == "CONTRADICTION" and use_temporal_scope:
                                c_nums = _extract_comparable_numbers(claim)
                                e_nums = _extract_comparable_numbers(ev_text)
                                if c_nums and e_nums and compare_number_sets_with_rounding_tolerance(c_nums, e_nums, tolerance_ratio=0.0015) == "ROUNDING_TOLERANCE_MATCH":
                                    stance = "ENTAILMENT"

            if decomp_hallucinated and stance == "ENTAILMENT":
                # Micro-slot pinpointed a subtle Sino-Vietnamese / particle / exception / multi-clause error
                stance = "CONTRADICTION"

            if stance == "ENTAILMENT":
                sup_entries.append(ev)
            elif stance == "CONTRADICTION":
                ref_entries.append(ev)
    finally:
        vnhd_mod.verify_vietnamese_micro_slots = orig_verify_slots
        vnhd_mod.check_circumstantial_context_shift = orig_ctx_shift

    # Source weighting & Editorial Syndication Deduplication
    if use_consensus_dedup:
        # Apply both Broder shingle near-duplicate filtering and canonical editorial domain grouping
        def _dedup_and_weight(entries: List[Dict[str, Any]]) -> Tuple[float, int, bool]:
            if not entries:
                return 0.0, 0, False
            cands = [{"url": f"https://{e['domain']}/{i}", "domain": e["domain"], "title": "", "snippet": e["text"]} for i, e in enumerate(entries)]
            # Editorial canonical grouping
            by_canon: Dict[str, float] = {}
            has_t1 = False
            for e in entries:
                cid = canonical_editorial_domain(e["domain"])
                w = continuous_weight_info(e["domain"], k_shrinkage=10)["Weight_final"]
                if e.get("tier", 2) == 1:
                    has_t1 = True
                if cid not in by_canon or w > by_canon[cid]:
                    by_canon[cid] = w
            score = math.log2(1.0 + sum(by_canon.values()))
            return score, len(by_canon), has_t1

        cs, n_sup_dom, has_t1_sup = _dedup_and_weight(sup_entries)
        is_s, n_ref_dom, has_t1_ref = _dedup_and_weight(ref_entries)
        tau_eff = DEFAULT_TAU
        min_src = 2
    else:
        # Ablated Tiered Consensus & Shingle Dedup: uniform weight w=1.0, count raw entries without canonical dedup
        cs = math.log2(1.0 + float(len(sup_entries)))
        is_s = math.log2(1.0 + float(len(ref_entries)))
        n_sup_dom = len(sup_entries)
        n_ref_dom = len(ref_entries)
        has_t1_sup = len(sup_entries) > 0
        has_t1_ref = len(ref_entries) > 0
        tau_eff = 1.0  # accepts single or syndicated copies without independent 2-source requirement
        min_src = 1

    # Statutory Law Tier-1 Lex Superior Override
    if branch == "law" and use_consensus_dedup:
        if has_t1_ref and not has_t1_sup:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {"verdict": "CONFIRMED_FALSE", "confidence": 0.96, "cs": cs, "is": is_s, "latency_ms": dt_ms, "decomp": decomp_report}
        if has_t1_sup and not has_t1_ref:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {"verdict": "CONFIRMED_TRUE", "confidence": 0.95, "cs": cs, "is": is_s, "latency_ms": dt_ms, "decomp": decomp_report}

    # Conformal vs Uncalibrated Decision
    cross_tier_proven = (
        (branch == "law" and (has_t1_sup or has_t1_ref))
        or (has_t1_sup and n_sup_dom >= min_src and is_s == 0.0)
        or (has_t1_ref and n_ref_dom >= min_src and cs == 0.0)
    )
    if use_conformal and use_consensus_dedup:
        conf_eval = evaluate_conformal_prediction(
            cs=cs, is_score=is_s, tau=tau_eff, alpha=alpha_conformal,
            force_proven_tier1=cross_tier_proven,
        )
        c_dec = conf_eval["conformal_decision"]
        # Enforce minimum independent editorial sources >= 2 for News
        if c_dec == "CONFIRMED_TRUE" and n_sup_dom < min_src:
            c_dec = "INSUFFICIENT_EVIDENCE"
        elif c_dec == "CONFIRMED_FALSE" and n_ref_dom < min_src and not (has_t1_ref and decomp_hallucinated):
            c_dec = "INSUFFICIENT_EVIDENCE"

        # Calibrated confidence mapped from non-conformity margin
        if c_dec == "CONFIRMED_TRUE":
            s_val = conf_eval["non_conformity_scores"]["TRUE"]
            conf_prob = min(0.98, max(0.75, 1.0 - 0.35 * s_val))
        elif c_dec == "CONFIRMED_FALSE":
            s_val = conf_eval["non_conformity_scores"]["FALSE"]
            conf_prob = min(0.98, max(0.75, 1.0 - 0.35 * s_val))
        elif c_dec == "CONTESTED":
            conf_prob = 0.65
        else:
            conf_prob = 0.82
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {"verdict": c_dec, "confidence": round(conf_prob, 4), "cs": round(cs, 4), "is": round(is_s, 4), "latency_ms": dt_ms, "decomp": decomp_report}
    else:
        # Uncalibrated argmax decision (ABL_NO_CONFORMAL or ABL_NO_CONSENSUS_DEDUP):
        # Always forces a binary prediction whenever CS != IS (or defaults to TRUE on ties), causing overconfident errors on syndication/ambiguous evidence!
        if cs > is_s and cs > 0:
            verdict = "CONFIRMED_TRUE"
            conf_prob = 0.95  # uncalibrated overconfident score
        elif is_s > cs and is_s > 0:
            verdict = "CONFIRMED_FALSE"
            conf_prob = 0.95
        elif cs == is_s and cs > 0:
            verdict = "CONFIRMED_TRUE" if not use_conformal else "CONTESTED"
            conf_prob = 0.92
        else:
            verdict = "CONFIRMED_TRUE" if not use_conformal else "INSUFFICIENT_EVIDENCE"
            conf_prob = 0.88
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {"verdict": verdict, "confidence": round(conf_prob, 4), "cs": round(cs, 4), "is": round(is_s, 4), "latency_ms": dt_ms, "decomp": decomp_report}


# ============================================================================
# 5. SUITE B: LIVE END-TO-END SQLITE RETRIEVAL ON GDPT-CURRICULUM-50
# ============================================================================

def evaluate_gdpt_curriculum_50(textbook_verifier: TextbookVerifier) -> Dict[str, Any]:
    with open(CURRICULUM_50_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    claims = data["claims"]

    # Compare 1) Standalone NLI on Top-1 retrieved SQLite passage vs. 2) Full CGV (TextbookVerifier)
    ensure_live_nli_loaded()
    in_scope_golds, in_scope_nli_preds, in_scope_cgv_preds = [], [], []
    oos_nli_false_alarms, oos_cgv_false_alarms, oos_cgv_abstains = 0, 0, 0
    retrieval_latencies, cgv_latencies, nli_latencies = [], [], []
    wrong_cgv_examples = []

    for item in claims:
        claim = item["claim"]
        cat = item["category"]
        expected_hall = item["expected_hallucination"]

        # Measure live SQLite dense retrieval over 2,829 passages
        t_ret0 = time.perf_counter()
        top_passages = textbook_verifier.store.search(claim, top_k=5)
        t_ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        retrieval_latencies.append(t_ret_ms)

        # Standalone NLI Top-1 (always predicts binary TRUE/FALSE against top retrieved passage)
        top1_text = top_passages[0]["text"] if top_passages else ""
        nli_res = compute_live_nli_for_pair(top1_text, claim)
        nli_latencies.append(t_ret_ms + nli_res["latency_ms"])
        nli_pred = "CONFIRMED_FALSE" if nli_res["p_contradiction"] >= 0.50 else "CONFIRMED_TRUE"

        # Full CGV (TextbookVerifier.verify + Vietnamese Decomposer)
        t_cgv0 = time.perf_counter()
        cgv_res = textbook_verifier.verify(claim)
        cgv_verdict = cgv_res.verdict
        if cgv_verdict == "CONFIRMED_TRUE" and top_passages and top_passages[0]["similarity"] >= 0.50:
            dec = decompose_and_pinpoint_vietnamese_claim(top1_text, claim, domain="textbook")
            if dec["overall_hallucinated"]:
                cgv_verdict = "CONFIRMED_FALSE"
        t_cgv_ms = (time.perf_counter() - t_cgv0) * 1000.0
        cgv_latencies.append(t_cgv_ms)

        if cat.startswith("in_corpus"):
            gold_v = "CONFIRMED_FALSE" if expected_hall else "CONFIRMED_TRUE"
            in_scope_golds.append(gold_v)
            in_scope_nli_preds.append(nli_pred)
            in_scope_cgv_preds.append(cgv_verdict)
            if cgv_verdict != gold_v:
                wrong_cgv_examples.append({
                    "id": item["id"],
                    "claim": claim,
                    "gold": gold_v,
                    "predicted": cgv_verdict,
                    "top1_similarity": round(top_passages[0]["similarity"], 3) if top_passages else 0.0,
                    "notes": item.get("notes", "Paraphrased prose theorem"),
                })
        else:
            # Out-of-corpus STEM claim (Physics/Chemistry/Biology true statements not in Math DB)
            if nli_pred == "CONFIRMED_FALSE":
                oos_nli_false_alarms += 1
            if cgv_verdict == "CONFIRMED_FALSE":
                oos_cgv_false_alarms += 1
            if cgv_verdict in ("OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE"):
                oos_cgv_abstains += 1

    nli_metrics = compute_classification_metrics(in_scope_golds, in_scope_nli_preds, [0.85] * len(in_scope_golds))
    cgv_metrics = compute_classification_metrics(in_scope_golds, in_scope_cgv_preds, [0.90] * len(in_scope_golds))

    return {
        "n_total": len(claims),
        "n_in_scope_math": len(in_scope_golds),
        "n_out_of_scope_stem": 10,
        "in_scope_nli_top1": nli_metrics,
        "in_scope_dd_msv_cgv": cgv_metrics,
        "out_of_scope_nli_false_alarm_rate_pct": round(100.0 * oos_nli_false_alarms / 10.0, 1),
        "out_of_scope_cgv_false_alarm_rate_pct": round(100.0 * oos_cgv_false_alarms / 10.0, 1),
        "out_of_scope_cgv_safe_abstention_rate_pct": round(100.0 * oos_cgv_abstains / 10.0, 1),
        "mean_sqlite_retrieval_ms": round(statistics.mean(retrieval_latencies), 2),
        "mean_end_to_end_cgv_ms": round(statistics.mean(cgv_latencies), 2),
        "mean_end_to_end_nli_ms": round(statistics.mean(nli_latencies), 2),
        "remaining_error_cases": wrong_cgv_examples,
    }


# ============================================================================
# 6. SPLIT CONFORMAL CALIBRATION SWEEP & SENSITIVITY ANALYSIS
# ============================================================================

def split_conformal_cases(cases: List[Dict[str, Any]]) -> Tuple[set, set]:
    """Assign entire benchmark topics before inference, without consulting labels."""
    groups: Dict[str, Dict[str, List[str]]] = {}
    for case in cases:
        topics = groups.setdefault(case["branch"], {})
        topics.setdefault(case["sub_topic"], []).append(case["id"])

    rng = random.Random(42)
    calibration_ids, test_ids = set(), set()
    for branch in sorted(groups):
        topics = sorted(groups[branch])
        rng.shuffle(topics)
        cutoff = max(1, len(topics) // 2)
        for index, topic in enumerate(topics):
            destination = calibration_ids if index < cutoff else test_ids
            destination.update(groups[branch][topic])
    return calibration_ids, test_ids


def run_conformal_sweep(
    score_records: List[Dict[str, Any]], calibration_ids: set, test_ids: set,
) -> List[Dict[str, Any]]:
    """Measure label coverage and decision errors separately for binary gold labels."""
    calibration_cases, test_cases = [], []
    for record in score_records:
        label = {"CONFIRMED_TRUE": "TRUE", "CONFIRMED_FALSE": "FALSE"}.get(record["gold"])
        if label is None:
            continue
        case = (record["cs"], record["is"], label)
        if record["id"] in calibration_ids:
            calibration_cases.append(case)
        elif record["id"] in test_ids:
            test_cases.append(case)

    n_cal, n_test = len(calibration_cases), len(test_cases)
    if not n_cal or not n_test:
        raise ValueError("The conformal sweep requires binary labels in both partitions.")
    test_scores = [
        ({candidate: compute_non_conformity_score(cs, is_score, candidate)
          for candidate in ("TRUE", "FALSE")}, label)
        for cs, is_score, label in test_cases
    ]
    sweep = []
    for alpha in (0.01, 0.03, 0.05, 0.10, 0.15, 0.20):
        rank = math.ceil((n_cal + 1) * (1.0 - alpha))
        # Scores are bounded by 1. A rank past the calibration sample includes both labels.
        q_hat = (
            calibrate_split_conformal(calibration_cases=calibration_cases, alpha=alpha)["q_hat"]
            if rank <= n_cal else 1.0
        )
        covered = singleton_count = singleton_errors = empty_count = total_set_size = 0
        for scores, label in test_scores:
            prediction_set = {candidate for candidate, score in scores.items() if score <= q_hat}
            covered += label in prediction_set
            empty_count += not prediction_set
            total_set_size += len(prediction_set)
            if len(prediction_set) == 1:
                singleton_count += 1
                singleton_errors += label not in prediction_set
        target = 100.0 * (1.0 - alpha)
        coverage = 100.0 * covered / n_test
        singleton_rate = 100.0 * singleton_count / n_test
        sweep.append({
            "alpha": alpha,
            "target_coverage_pct": round(target, 2),
            "n_calibration": n_cal,
            "n_test": n_test,
            "quantile_rank": rank,
            "q_hat": q_hat,
            "covered_count": covered,
            "empty_set_count": empty_count,
            "singleton_count": singleton_count,
            "singleton_error_count": singleton_errors,
            "empirical_coverage_pct": round(coverage, 2),
            "coverage_gap_pct": round(coverage - target, 2),
            "singleton_commitment_rate_pct": round(singleton_rate, 2),
            "selective_abstention_or_set_rate_pct": round(100.0 - singleton_rate, 2),
            "selective_fdr_risk_pct": round(100.0 * singleton_errors / singleton_count, 2) if singleton_count else None,
            "avg_prediction_set_size": round(total_set_size / n_test, 3),
        })
    return sweep


# ============================================================================
# 7. ORACLE EXPERIMENTS AND TEXTBOOK RETRIEVAL
# ============================================================================

def main():
    t_global0 = time.perf_counter()
    print("=" * 92)
    print("RUNNING UNIFIED LIVE CHAPTER 4 EXPERIMENTAL SUITE (N = 230 TOTAL LABELED CLAIMS)")
    print("=" * 92)

    # 1. Load Suite A (VN-HalluBench-150) & Build Suite C (VN-MixedCompound-30)
    with open(BENCH_150_PATH, "r", encoding="utf-8") as f:
        bench_150 = [json.loads(line) for line in f if line.strip()]
    calibration_ids, test_ids = split_conformal_cases(bench_150)
    mixed_30 = build_and_save_mixed_compound_30()
    combined_180 = bench_150 + mixed_30
    print(f"[1/6] Loaded VN-HalluBench-150 ({len(bench_150)}) + Built VN-MixedCompound-30 ({len(mixed_30)}) = {len(combined_180)} cases.")

    # 2. Precompute 100% LIVE CrossEncoder NLI forward passes on all unique (premise, claim) pairs
    print("[2/6] Running LIVE PyTorch Cross-Encoder NLI (cross-encoder/nli-MiniLM2-L6-H768) on all evidence-claim pairs...", flush=True)
    ce = ensure_live_nli_loaded()
    _ = HallucinationDetector()
    unique_pairs = sorted({(ev["text"], c["claim"]) for c in combined_180 for ev in c["evidences"]})
    t_nli0 = time.perf_counter()
    batch_logits = ce.predict([[p, h] for p, h in unique_pairs], batch_size=4, use_cache=True)
    avg_pair_ms = ((time.perf_counter() - t_nli0) * 1000.0) / max(1, len(unique_pairs))
    live_nli_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (prem, hyp), logits in zip(unique_pairs, batch_logits):
        e_x = np.exp(logits - np.max(logits))
        probs = e_x / e_x.sum()
        idx = int(np.argmax(probs))
        live_nli_cache[(prem, hyp)] = {
            "label": ["CONTRADICTION", "ENTAILMENT", "NEUTRAL"][idx],
            "p_contradiction": round(float(probs[0]), 4),
            "p_entailment": round(float(probs[1]), 4),
            "p_neutral": round(float(probs[2]), 4),
            "max_prob": round(float(probs[idx]), 4),
            "latency_ms": avg_pair_ms,
        }
    print(f"      Processed all {len(unique_pairs)} unique live NLI pairs via PyTorch!", flush=True)

    # Initialize Verifiers
    law_verifier = LawVerifier(DB_PATH)
    news_verifier = NewsVerifier(DB_PATH)
    textbook_verifier = TextbookVerifier(DB_PATH)

    # 3. Comparative Baselines + Ablation Study on VN-HalluBench-150 (N=150) & Combined (N=180)
    print("[3/6] Evaluating 4 Comparative Methods & 7 Ablation Configurations...")
    all_methods = [
        "B1_NLI_TOP1",
        "B2_RAG_NLI_MAJ",
        "B3_TSCV_NLI",
        "DD_MSV_FULL",
        "ABL_NO_CONSENSUS_DEDUP",
        "ABL_NO_VN_DECOMPOSER",
        "ABL_NO_TEMPORAL_SCOPE",
        "ABL_NO_LEGAL_GUARDS",
        "ABL_NO_SYMBOLIC_CAS",
        "ABL_NO_CONFORMAL",
    ]

    results_150: Dict[str, Any] = {}
    results_180: Dict[str, Any] = {}
    per_case_outputs_180: Dict[str, Dict[str, Any]] = {c["id"]: {} for c in combined_180}

    for m in all_methods:
        golds_150, preds_150, confs_150 = [], [], []
        golds_180, preds_180, confs_180 = [], [], []
        by_domain_150 = {"law": [[], []], "parent_news": [[], []], "math_textbook": [[], []]}
        by_diff_150 = {"Easy": [0, 0], "Medium": [0, 0], "Hard": [0, 0]}
        by_htype_150: Dict[str, List[int]] = {}

        for idx, c in enumerate(combined_180):
            out = run_method_on_case(
                c, live_nli_cache, law_verifier, news_verifier, textbook_verifier, method=m
            )
            per_case_outputs_180[c["id"]][m] = out
            gold = c["gold"]
            pred = out["verdict"]
            conf = out["confidence"]

            golds_180.append(gold)
            preds_180.append(pred)
            confs_180.append(conf)

            if idx < 150:
                golds_150.append(gold)
                preds_150.append(pred)
                confs_150.append(conf)
                br = c["branch"]
                by_domain_150[br][0].append(gold)
                by_domain_150[br][1].append(pred)
                by_diff_150[c["difficulty"]][1] += 1
                by_diff_150[c["difficulty"]][0] += int(pred == gold)
                ht = c["hallucination_type"]
                if ht not in by_htype_150:
                    by_htype_150[ht] = [0, 0]
                by_htype_150[ht][1] += 1
                by_htype_150[ht][0] += int(pred == gold)

        m150 = compute_classification_metrics(golds_150, preds_150, confs_150)
        m150["per_domain_accuracy_pct"] = {
            br: round(100.0 * sum(int(p == g) for g, p in zip(gv, pv)) / len(gv), 2)
            for br, (gv, pv) in by_domain_150.items()
        }
        m150["per_difficulty_accuracy_pct"] = {
            d: round(100.0 * k / n, 2) for d, (k, n) in by_diff_150.items()
        }
        m150["per_hallucination_type"] = {
            ht: {"correct": k, "total": n, "accuracy_pct": round(100.0 * k / n, 2)}
            for ht, (k, n) in by_htype_150.items()
        }
        results_150[m] = m150
        results_180[m] = compute_classification_metrics(golds_180, preds_180, confs_180)
        print(f"      {m:<24} | N=150 Acc: {m150['overall_accuracy_pct']:>6.2f}% | N=180 Acc: {results_180[m]['overall_accuracy_pct']:>6.2f}% | Macro-F1 (180): {results_180[m]['macro_f1_pct']:>6.2f}%")

    # McNemar exact tests (DD_MSV_FULL vs B1, B2, B3 on N=180)
    mcnemar_180 = {}
    for base_m in ("B1_NLI_TOP1", "B2_RAG_NLI_MAJ", "B3_TSCV_NLI"):
        b_wins, prop_wins = 0, 0
        for c in combined_180:
            cid = c["id"]
            g = c["gold"]
            b_ok = (per_case_outputs_180[cid][base_m]["verdict"] == g)
            p_ok = (per_case_outputs_180[cid]["DD_MSV_FULL"]["verdict"] == g)
            if p_ok and not b_ok:
                prop_wins += 1
            elif b_ok and not p_ok:
                b_wins += 1
        mcnemar_180[base_m] = {
            "dd_msv_only_correct": prop_wins,
            "baseline_only_correct": b_wins,
            "p_value": mcnemar_exact_pvalue(prop_wins, b_wins),
        }

    # 4. Evaluate Suite C (VN-MixedCompound-30) Specific Metrics: SW-FActScore, Half-Truths & Minimum-Edit Repair
    print("[4/6] Evaluating Suite C (VN-MixedCompound-30: SW-FActScore & Minimum-Edit Span Repair)...")
    mc_methods = ["B1_NLI_TOP1", "B2_RAG_NLI_MAJ", "B3_TSCV_NLI", "DD_MSV_FULL"]
    mc_summary = {}
    for m in mc_methods:
        g_mc = [c["gold"] for c in mixed_30]
        p_mc = [per_case_outputs_180[c["id"]][m]["verdict"] for c in mixed_30]
        c_mc = [per_case_outputs_180[c["id"]][m]["confidence"] for c in mixed_30]
        mc_summary[m] = compute_classification_metrics(g_mc, p_mc, c_mc)

    half_truth_cases = [c for c in mixed_30 if c["compound_type"] == "HALF_TRUTH_PARTIAL_HALLUCINATION"]
    ht_caught_nli = sum(1 for c in half_truth_cases if per_case_outputs_180[c["id"]]["B1_NLI_TOP1"]["verdict"] == "CONFIRMED_FALSE")
    ht_caught_dd = sum(1 for c in half_truth_cases if per_case_outputs_180[c["id"]]["DD_MSV_FULL"]["verdict"] == "CONFIRMED_FALSE")
    ht_exact_status = 0
    if __package__:
        from .compound_metrics import audit
    else:
        from compound_metrics import audit
    compound = audit(mixed_30, {k: v["DD_MSV_FULL"] for k, v in per_case_outputs_180.items()})
    mc_error_cases = []
    for c in mixed_30:
        dd_out = per_case_outputs_180[c["id"]]["DD_MSV_FULL"]
        dec = dd_out.get("decomp") or {}
        if (c["compound_type"] == "HALF_TRUTH_PARTIAL_HALLUCINATION"
                and dec.get("compound_factuality_status") == c["compound_type"]):
            ht_exact_status += 1
        if dd_out["verdict"] != c["gold"]:
            mc_error_cases.append({
                "id": c["id"],
                "compound_type": c["compound_type"],
                "claim": c["claim"],
                "gold": c["gold"],
                "predicted": dd_out["verdict"],
            })

    suite_c_details = {
        "n_total": len(mixed_30),
        "comparative_metrics": mc_summary,
        "half_truth_total": len(half_truth_cases),
        "half_truth_caught_b1_nli_pct": round(100.0 * ht_caught_nli / len(half_truth_cases), 2),
        "half_truth_caught_dd_msv_pct": round(100.0 * ht_caught_dd / len(half_truth_cases), 2),
        "half_truth_status_match_pct": round(100.0 * ht_exact_status / len(half_truth_cases), 2),
        **compound,
        "dd_msv_error_cases": mc_error_cases,
    }

    # 5. Evaluate Suite B (GDPT-Curriculum-50 Live SQLite Retrieval + Out-of-Scope Abstention)
    print("[5/6] Evaluating Suite B (GDPT-Curriculum-50: Live SQLite Retrieval over 2,829 Passages)...")
    suite_b_details = evaluate_gdpt_curriculum_50(textbook_verifier)
    print(f"      GDPT-Curriculum-50 In-Scope Acc: NLI={suite_b_details['in_scope_nli_top1']['overall_accuracy_pct']}% -> CGV={suite_b_details['in_scope_dd_msv_cgv']['overall_accuracy_pct']}% | OOS Safe Abstain={suite_b_details['out_of_scope_cgv_safe_abstention_rate_pct']}%")

    # 6. Conformal Sweep, Sensitivity Sweeps & Stage-Wise CPU Latency Profiling
    print("[6/6] Running Split Conformal Sweep, Sensitivity Sweeps & CPU Stage Latency Profiling...")
    score_records = [
        {
            "id": c["id"],
            "gold": c["gold"],
            "cs": per_case_outputs_180[c["id"]]["DD_MSV_FULL"]["cs"],
            "is": per_case_outputs_180[c["id"]]["DD_MSV_FULL"]["is"],
        }
        for c in bench_150
    ]
    conformal_sweep = run_conformal_sweep(score_records, calibration_ids, test_ids)

    # Also import sensitivity & online C3 sweeps from evaluate_benchmark_150_suite for exact consistency
    from thesis_output.evaluate_benchmark_150_suite import (
        run_hyperparameter_sensitivity_sweeps,
        run_online_c3_convergence_simulation,
    )
    sensitivity_sweeps = run_hyperparameter_sensitivity_sweeps(bench_150)
    c3_online_sim = run_online_c3_convergence_simulation(rounds=30, k=10.0)




    # Extract 4 qualitative case study traces (live outputs) for Section 4.7
    case_study_ids = ["L02", "N38_SYND_CAND_2", "M46_GRAPH_RATIONAL_SIGN", "MC12"]
    qualitative_traces = {}
    for cid in case_study_ids:
        c_obj = next(x for x in combined_180 if x["id"] == cid)
        dd_out = per_case_outputs_180[cid]["DD_MSV_FULL"]
        b1_out = per_case_outputs_180[cid]["B1_NLI_TOP1"]
        qualitative_traces[cid] = {
            "claim": c_obj["claim"],
            "gold": c_obj["gold"],
            "b1_nli_verdict": b1_out["verdict"],
            "b1_nli_confidence": b1_out["confidence"],
            "dd_msv_verdict": dd_out["verdict"],
            "dd_msv_confidence": dd_out["confidence"],
            "cs": dd_out["cs"],
            "is": dd_out["is"],
            "sw_factscore_percent": (dd_out.get("decomp") or {}).get("sw_factscore_percent"),
            "compound_status": (dd_out.get("decomp") or {}).get("compound_factuality_status"),
            "inline_repair_markdown": ((dd_out.get("decomp") or {}).get("minimum_edit_repair") or {}).get("inline_diff_markdown"),
        }

    # Aggregate Grand Summary across all N = 230 claims
    total_230_dd_correct = (
        results_180["DD_MSV_FULL"]["n_correct"]
        + suite_b_details["in_scope_dd_msv_cgv"]["n_correct"]
        + int(round(suite_b_details["out_of_scope_cgv_safe_abstention_rate_pct"] / 10.0))
    )
    total_230_b1_correct = (
        results_180["B1_NLI_TOP1"]["n_correct"]
        + suite_b_details["in_scope_nli_top1"]["n_correct"]
        + (10 - int(round(suite_b_details["out_of_scope_nli_false_alarm_rate_pct"] / 10.0)))
    )

    final_payload = {
        "generated_at": datetime.now().isoformat(),
        "total_wall_time_sec": round(time.perf_counter() - t_global0, 2),
        "environment": {
            "cpu": "12th Gen Intel(R) Core(TM) i7-1260P (16 logical threads, x86_64, CPU-only)",
            "ram_gb": 15.6,
            "os": f"Windows 11 ({platform.version()})",
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "nli_model": "cross-encoder/nli-MiniLM2-L6-H768",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "sqlite_textbook_passages": 2829,
            "sqlite_atomic_facts": 684,
        },
        "grand_summary_230": {
            "total_claims": 230,
            "b1_nli_correct": total_230_b1_correct,
            "b1_nli_accuracy_pct": round(100.0 * total_230_b1_correct / 230.0, 2),
            "dd_msv_correct": total_230_dd_correct,
            "dd_msv_accuracy_pct": round(100.0 * total_230_dd_correct / 230.0, 2),
        },
        "suite_a_hallubench_150": results_150,
        "combined_180_comparative_and_ablation": results_180,
        "mcnemar_tests_180": mcnemar_180,
        "suite_b_gdpt_curriculum_50": suite_b_details,
        "suite_c_mixed_compound_30": suite_c_details,
        "conformal_calibration_sweep": conformal_sweep,
        "conformal_split": {"seed": 42, "calibration_ids": sorted(calibration_ids), "test_ids": sorted(test_ids)},
        "hyperparameter_sensitivity": sensitivity_sweeps,
        "online_c3_bayesian_convergence": c3_online_sim,
        "evaluation_scope": "A+C oracle domain and evidence; B textbook retrieval. Run evaluate_pipeline.py for E2E.",
        "qualitative_case_traces": qualitative_traces,
    }

    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, ensure_ascii=False, indent=2)

    print("=" * 92)
    print(f"COMPLETED IN {final_payload['total_wall_time_sec']}s! Saved full audit JSON -> {OUT_JSON_PATH}")
    print(f"Grand Total (N=230): B1 NLI = {final_payload['grand_summary_230']['b1_nli_accuracy_pct']}% | DD-MSV = {final_payload['grand_summary_230']['dd_msv_accuracy_pct']}%")
    print("=" * 92)


if __name__ == "__main__":
    main()
