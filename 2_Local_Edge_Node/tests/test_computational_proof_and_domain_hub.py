"""
Test Suite: Live Computational Proof Engine & Microsoft-like Domain Hub
========================================================================
Kiểm tra toàn diện 2 module mới:
1. ComputationalProofEngine: giải tích phân, đạo hàm tại điểm, giới hạn, giải phương trình trực tiếp qua SymPy.
2. Tích hợp TextbookVerifier: tự động kích hoạt Computational Proof khi phát hiện bài toán số học.
3. DomainHubManager: tạo Workspace, quản lý Role, đóng gói .domainpack (SHA-256) và nạp tức thì vào SQLite (Zero-Retraining).
"""

import os
import sys
import unittest
import shutil

# Ensure offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..")))

from nlp_engine.computational_verifier import ComputationalProofEngine
from nlp_engine.textbook_verifier import TextbookVerifier
from nlp_engine.domain_hub import (
    DomainHubManager, DomainKnowledgePack, Role, Permission, build_default_domain_packs
)

TEST_DB_PATH = os.path.normpath(os.path.join(_HERE, "..", "test_domain_hub_temp.db"))
TEST_REGISTRY_PATH = os.path.normpath(os.path.join(_HERE, "..", "test_registry_temp.db"))
TEST_PACKS_DIR = os.path.normpath(os.path.join(_HERE, "..", "test_packs_temp"))


class TestComputationalProofEngine(unittest.TestCase):
    def setUp(self):
        self.engine = ComputationalProofEngine()

    def test_definite_integral_correct(self):
        claim = "Tích phân từ 0 đến 2 của 3*x^2 - 2*x bằng 4"
        res = self.engine.verify_claim(claim)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_TRUE")
        self.assertEqual(res["actual_value"], "4")
        self.assertIn("∫_{0}^{2}", res["proof"])

    def test_definite_integral_incorrect(self):
        claim = "Tích phân từ 0 đến 2 của 3*x^2 - 2*x bằng 6"
        res = self.engine.verify_claim(claim)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_FALSE")
        self.assertEqual(res["actual_value"], "4")
        self.assertIn("Sai lệch kết quả số học", res["explanation"])

    def test_derivative_at_point_correct(self):
        claim = "Đạo hàm của hàm số y = x^3 - 3*x tại điểm x = 2 bằng 9"
        res = self.engine.verify_claim(claim)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_TRUE")
        self.assertEqual(res["actual_value"], "9")

    def test_derivative_at_point_incorrect(self):
        claim = "Đạo hàm của hàm số y = x^3 - 3*x tại điểm x = 2 bằng 5"
        res = self.engine.verify_claim(claim)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_FALSE")
        self.assertEqual(res["actual_value"], "9")
        self.assertIn("Sai lệch hệ số đạo hàm", res["explanation"])

    def test_limit_correct(self):
        claim = "Giới hạn của (x^2 - 1)/(x - 1) khi x tiến về 1 bằng 2"
        res = self.engine.verify_claim(claim)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_TRUE")
        self.assertEqual(res["actual_value"], "2")

    def test_quadratic_solve(self):
        claim_correct = "Phương trình x^2 - 4*x + 3 = 0 có nghiệm là x = 1 và x = 3"
        res = self.engine.verify_claim(claim_correct)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict"], "CONFIRMED_TRUE")

        claim_wrong = "Phương trình x^2 - 4*x + 3 = 0 có nghiệm là x = 2 và x = 5"
        res_wrong = self.engine.verify_claim(claim_wrong)
        self.assertIsNotNone(res_wrong)
        self.assertEqual(res_wrong["verdict"], "CONFIRMED_FALSE")


class TestTextbookVerifierIntegration(unittest.TestCase):
    def setUp(self):
        db_path = os.path.normpath(os.path.join(_HERE, "..", "local_database.db"))
        self.verifier = TextbookVerifier(db_path=db_path)

    def test_computational_proof_in_textbook_verifier(self):
        claim_integral = "Tích phân từ 0 đến 1 của 2*x + 1 bằng 2"
        res = self.verifier.verify(claim_integral)
        self.assertEqual(res.verdict, "CONFIRMED_TRUE")
        self.assertEqual(res.confidence_percent, 99.0)
        self.assertIn("[SymPy CAS Proof]", res.explanation)

    def test_computational_refutation_in_textbook_verifier(self):
        claim_integral_wrong = "Tích phân từ 0 đến 1 của 2*x + 1 bằng 5"
        res = self.verifier.verify(claim_integral_wrong)
        self.assertEqual(res.verdict, "CONFIRMED_FALSE")
        self.assertEqual(res.confidence_percent, 99.0)
        self.assertIn("[SymPy CAS Refutation]", res.explanation)


class TestDomainHubEcosystem(unittest.TestCase):
    def setUp(self):
        if os.path.exists(TEST_DB_PATH):
            os.remove(TEST_DB_PATH)
        if os.path.exists(TEST_REGISTRY_PATH):
            os.remove(TEST_REGISTRY_PATH)
        if os.path.exists(TEST_PACKS_DIR):
            shutil.rmtree(TEST_PACKS_DIR)

        self.hub = DomainHubManager(hub_db_path=TEST_REGISTRY_PATH)

    def tearDown(self):
        if os.path.exists(TEST_DB_PATH):
            os.remove(TEST_DB_PATH)
        if os.path.exists(TEST_REGISTRY_PATH):
            os.remove(TEST_REGISTRY_PATH)
        if os.path.exists(TEST_PACKS_DIR):
            shutil.rmtree(TEST_PACKS_DIR)

    def test_workspace_and_member_creation(self):
        ws_res = self.hub.create_workspace(
            workspace_id="to_toan_thpt_chuyen",
            name="Tổ Toán THPT Chuyên",
            organization="Trường THPT Chuyên ABC",
            owner_user="gv_toan_truong"
        )
        self.assertEqual(ws_res["status"], "success")

        # Thêm thành viên
        mem_res = self.hub.add_member("to_toan_thpt_chuyen", "gv_nguyen_van_a", Role.CONTRIBUTOR)
        self.assertEqual(mem_res["status"], "success")
        self.assertEqual(mem_res["role"], Role.CONTRIBUTOR)

    def test_build_and_share_domain_packs(self):
        packs = build_default_domain_packs(output_dir=TEST_PACKS_DIR)
        self.assertIn("math", packs)
        self.assertIn("legal", packs)
        self.assertIn("parent_news", packs)

        math_pack = packs["math"]
        # Kiểm tra tính toàn vẹn mã băm SHA-256
        h = math_pack.compute_hash()
        self.assertTrue(len(h) == 64)

        # Chia sẻ cho workspace
        share_res = self.hub.publish_and_share_pack(
            pack=math_pack,
            target_workspace_ids=["to_toan_thpt_chuyen"],
            storage_dir=TEST_PACKS_DIR
        )
        self.assertEqual(share_res["status"], "success")
        self.assertTrue(os.path.isfile(share_res["file_path"]))

        # Nạp tức thì (Zero-Retraining Sync) vào local DB
        sync_res = self.hub.sync_pack_to_local_db(math_pack, TEST_DB_PATH)
        self.assertEqual(sync_res["status"], "success")
        self.assertTrue(sync_res["passages_added"] > 0)
        self.assertTrue(sync_res["zero_retraining"])


if __name__ == "__main__":
    unittest.main()

