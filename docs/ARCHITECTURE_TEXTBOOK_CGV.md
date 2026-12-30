# Kiến trúc CGV Đa Lớp (2026-10-03, cập nhật 2026-10-04: đã code đủ 4 lớp + Atomic Decomposition)

Sơ đồ hoạt động đầy đủ (Hình 1: luồng tổng thể, Hình 2: pipeline 4 lớp cho 1 mệnh đề nguyên tử) đã publish tại: https://claude.ai/artifact/MW61HL5ttR3mwDiCKPb1Rh

## Bối cảnh

Sau khi phát hiện lỗi bất đối xứng trong `TextbookVerifier.decide()` (ENTAILMENT không đòi điểm tối thiểu, CONTRADICTION phải đạt 85%) khiến 20/20 claim sai (đổi 1 dấu/1 từ) bị chấm CONFIRMED_TRUE, và xác nhận việc nâng ngưỡng tin cậy không giúp gì (coverage sụp 96%→30%, recall vẫn 0% — xem `textbook_eval_results.json` 2 lần chạy), đã thêm Lớp 1 (symbolic equivalence qua SymPy, file `formula_equivalence.py`). Sau đó mở rộng ra kiến trúc 4 lớp đầy đủ + bước tách claim nguyên tử — **tất cả đã code, test (unit + sweep trên 40 claim thật), đẩy máy ngày 2026-10-04.**

## Nguyên tắc thiết kế

3 lớp đầu là **chứng minh/đối chiếu chắc chắn** (không phải xác suất) — xác định được là dừng ngay (override, trước cả nhánh ENTAILMENT/CONTRADICTION của NLI), không cần hỏi NLI. Lớp 4 là **xác suất, dự phòng cuối cùng** — chỉ chạy khi cả 3 lớp trên đều trả "không xác định" (`None`) VÀ có `cov_backend` được cấu hình tường minh (mặc định `None` → Lớp 4 bị bỏ qua hoàn toàn, hành vi y hệt trước khi có lớp này).

- **Lớp 1 — Symbolic equivalence** (`formula_equivalence.py`): claim có công thức tường minh (dấu "="), dùng SymPy chứng minh tương đương đại số (ý tưởng gần với Xia et al., NeurIPS 2024). **Đã code (bản regex tay trích phương trình, chưa có autoformalize bằng LLM) + test + đẩy máy.** Validated: 8/8 claim sai dạng công thức bị bắt đúng, 0 false positive/40 claim.
- **Lớp 2 — Knowledge Graph grounding** (`textbook_kg.py`): rule-based (không LLM), trích triple (concept, relation, value) từ 3 trigger cố định (" được ký hiệu là ", " có đồ thị là ", "bằng số {e|pi|π|i}"), so khớp concept+relation giữa evidence/claim, value khác → REFUTED. Căn cứ: Liu et al., "KGAT," ACL 2020; Kim, Jun & Lee, "Atomic Contrastive Verification," *Mathematics* (MDPI) 2026. **Đã code + test + đẩy máy.** Validated: 4/4 claim sai dạng phân loại/ký hiệu bị bắt đúng (tb_010, tb_012, tb_014, tb_022), 0 false positive/40 claim. Có 1 bug tìm thấy và sửa trong lúc phát triển ("bằng số hạng" khớp nhầm trigger hằng số — đã thêm whitelist regex để chặn, có regression test riêng).
- **Lớp 3 — Lexicon đồng/trái nghĩa tiếng Việt** (`lexicon_contrast.py`): dùng `difflib.SequenceMatcher` tìm đoạn khác biệt từ-mức giữa evidence/claim, tra từ điển tay 10 cặp trái nghĩa + 2 cặp đồng nghĩa đặc thù Toán cấp 3 (vd "tổng"/"hiệu" = trái nghĩa → sai; "suy ra"/"nên" = đồng nghĩa → bỏ qua, đúng ví dụ gốc đã nêu), cộng 1 cơ chế riêng phát hiện thiếu cụm hệ số (vd "một phần ba" bị xoá). Căn cứ: Mrkšić et al., "Counter-fitting Word Vectors," NAACL 2016; Nguyen et al., "Vietnamese WordNet," GWC 2016. **Đã code + test + đẩy máy.** Validated: 6/6 claim sai dạng đổi từ/thiếu hệ số bị bắt đúng (tb_002, tb_024, tb_026, tb_028, tb_034, tb_040), 0 false positive/40 claim.
- **Lớp 4 — Chain-of-Verification (dự phòng, xác suất)** (`chain_of_verification.py`): sinh câu hỏi kiểm chứng con cho claim, trả lời riêng từng câu dựa evidence (không đọc claim nguyên câu 1 lượt), REFUTED nếu bất kỳ câu nào REFUTED, SUPPORTED chỉ khi tất cả SUPPORTED. Căn cứ: Dhuliawala et al., "Chain-of-Verification," Meta AI 2023. **Đã code + unit test (backend LLM GIẢ LẬP, xem GIỚI HẠN THẬT) + đẩy máy — CHƯA test với LLM thật (không có Ollama/API key trong sandbox phát triển), CHƯA đo được tác dụng thật lên accuracy.** Mặc định tắt (`cov_backend=None`), không ảnh hưởng hành vi hiện có cho tới khi user tự cắm 1 backend LLM thật.

**Quan trọng — đã loại bỏ ý tưởng ensemble nhiều model NLI làm bằng chứng chính**: lỗi lexical-overlap (Glockner 2018) là thiên lệch hệ thống của cả lớp model NLI huấn luyện kiểu SNLI/MNLI (McCoy, Pavlick & Linzen, "HANS," ACL 2019 — nhiều kiến trúc khác nhau, kể cả BERT, đều mắc cùng lỗi), không phải nhiễu ngẫu nhiên per-model — nên ensemble sẽ đồng thuận SAI giống nhau đúng ở case cần bắt, tạo cảm giác tin cậy giả. Đã code đúng nguyên tắc này trong `chain_of_verification.py`: `secondary_backend` (nếu có) CHỈ được phép hạ confidence khi bất đồng (xuống 30%), KHÔNG BAO GIỜ được dùng để nâng confidence hay làm bằng chứng — có unit test xác nhận cả 2 chiều (bất đồng/đồng thuận).

**Atomic Claim Decomposition** (SAFE, Wei et al., Google DeepMind/Stanford 2024): tách claim phức hợp thành từng mệnh đề nguyên tử trước khi chạy pipeline, gộp lại sau. **Đã code** (`TextbookVerifier.verify()` override + `_decompose()`/`_aggregate()`), tái dùng `claim_extractor.py` đã có sẵn trong repo (`BaseClaimExtractor`/`RuleBasedClaimExtractor`/`LLMClaimExtractor`) qua tham số constructor mới `claim_decomposer` (mặc định `None` → hành vi y hệt cũ). **Đã unit test với `RuleBasedClaimExtractor` thật (không cần LLM)** xác nhận đúng cơ chế tách/gộp và đúng fallback khi claim chỉ có 1 mệnh đề — nhưng CHƯA có claim phức hợp thật nào trong `textbook_eval.json` (cả 50 claim hiện tại đều là câu đơn) nên CHƯA đo được tác dụng thật lên accuracy.

## Nguyên tắc gộp verdict (Atomic Decomposition)

Verdict cuối của 1 claim = `CONFIRMED_FALSE` nếu có ≥1 mệnh đề nguyên tử `CONFIRMED_FALSE` (ở bất kỳ lớp nào, lấy confidence của mệnh đề sai có confidence CAO NHẤT); `CONFIRMED_TRUE` chỉ khi TẤT CẢ mệnh đề đều `CONFIRMED_TRUE` (lấy confidence THẤP NHẤT — "mắt xích yếu nhất"); `OUT_OF_SCOPE` nếu TẤT CẢ đều `OUT_OF_SCOPE`; còn lại → `INSUFFICIENT_EVIDENCE`.

## Thứ tự ưu tiên trong `decide()` (đã code)

```
symbolic_contra (Lớp 1) -> kg_contra (Lớp 2) -> lexicon_contra (Lớp 3)
  -> tier1_entail -> tier2_entail -> strong_contra (NLI)
  -> INSUFFICIENT_EVIDENCE -> [nếu cov_backend] Lớp 4 (CoVe)
```
Ceiling confidence khi 1 lớp override thắng: `{"symbolic": 95.0, "kg": 92.0, "lexicon": 90.0}` (nhân với `relevance_score`, không ép cứng 100%). Có unit test riêng xác nhận đúng thứ tự khi NHIỀU lớp cùng có tín hiệu True trên cùng 1 claim (Lớp 1 luôn thắng).

## Giới hạn thật còn lại (CHƯA giải quyết, đã biết từ trước)

2/20 claim sai trong `textbook_eval.json` KHÔNG bị bắt bởi bất kỳ lớp chứng minh/đối chiếu nào (Lớp 1/2/3 đều trả `None`), vẫn phải nhờ NLI (có thể sai) hoặc Lớp 4 (chưa test thật):
- **tb_032**: đổi THỨ TỰ `F(a)` / `F(b)` trong công thức tích phân — không phải đổi từ, không khớp trigger Lớp 2, không đổi đại số dạng Lớp 1 bắt được (biểu thức khác cấu trúc hoàn toàn khi hoán vị biến, SymPy coi 2 vế không tương đương kiểu khác với kiểu "đổi dấu" mà Lớp 1 đang xử lý — cần thêm logic riêng nếu muốn bắt, chưa làm).
- **tb_038**: thiếu cả bình phương và căn bậc hai trong công thức khoảng cách — cấu trúc câu khác quá nhiều so với nguồn để lexicon/KG xử lý được.

## Việc tiếp theo (bắt buộc trước khi báo cáo accuracy/recall mới)

Toàn bộ test trên CHỈ xác nhận ĐÚNG WIRING (unit test + sweep offline trên dữ liệu thật, NLI/CoVe dùng backend giả lập) — **CHƯA đo accuracy/recall thật của pipeline đầy đủ**. Bắt buộc chạy trên máy thật:

```powershell
cd FL_basic\2_Local_Edge_Node\nlp_engine
python test_lexicon_contrast.py
python test_textbook_kg.py
python test_chain_of_verification.py
python test_textbook_symbolic_override.py
python test_textbook_multilayer_integration.py
cd ..\..\thesis_output
python evaluate_domain.py --domain textbook
```

So sánh kết quả `evaluate_domain.py` mới với 2 lần chạy trước (96%/58.3% lúc chưa sửa gì, 30%/33.3% lúc thử ngưỡng entailment đã gỡ) để có bằng chứng thực nghiệm — dự đoán (CHƯA xác nhận): coverage giữ ~96% (không lọc gì ở retrieve), recall trên 20 claim sai tăng từ 8/20 (40%, chỉ Lớp 1) lên khoảng 18/20 (90%) nếu Lớp 2+3 hoạt động trên dữ liệu thật đúng như sweep offline, tb_032/tb_038 dự kiến vẫn sai trừ khi Lớp 4 (chưa test) tình cờ bắt được.
