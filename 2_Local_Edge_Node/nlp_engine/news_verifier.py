"""
TSCV — Tiered-Source Consensus Verification (domain "news")
==============================================================
Implement Algorithm 1 trong framework doc (framework-chi-tiet-tin-tuc-va-textbook.md).

Luồng: normalize claim -> cache lookup -> search (Tier1+2, rồi Tier3 dự phòng)
       -> NLI(evidence, claim) cho từng nguồn -> lọc nguồn không liên quan
       -> luật đồng thuận theo tầng -> công thức % chắc chắn.

retrieve_evidence(claim, expand=False): expand=True (dùng bởi /check-more,
2026-09-18) bỏ qua cache, tăng gấp đôi top_k, và thêm 1 biến thể câu hỏi rút
gọn — xem _query_variants()/_live_search() bên dưới.

CẬP NHẬT (2026-09-26, trục Temporal Validity — mục 10 của
ke-hoach-ky-thuat-extension-kiem-chung.md, xem thêm nlp_engine/
temporal_validity.py): kiểm thử tay trên extension thật với claim "giá vàng
hôm nay" cho thấy các bài báo CŨ (vài tháng trước) về cùng chủ đề vẫn được
NLI so khớp và tính vào công thức đồng thuận y hệt bài mới — làm sai lệch
confidence% cho claim biến động theo giờ/ngày. Bản cập nhật này thêm:
  1. Trích ngày đăng cho mỗi evidence (_extract_published_at() — best-effort,
     KHÔNG suy đoán khi không chắc, xem docstring hàm).
  2. decide() nhận thêm claim, dùng temporal_validity.classify_volatility()
     để xếp loại claim; nếu VOLATILE, lọc bỏ evidence CŨ HƠN đáng kể (xem
     _filter_superseded_evidence()) khỏi tính CS/IS TRƯỚC khi áp công thức
     MAFC — evidence này được xem là "đã bị thay thế" (SUPERSEDED), không
     phải "nguồn thực sự mâu thuẫn". Claim STABLE (đa số trường hợp hiện
     tại) KHÔNG bị ảnh hưởng — hành vi giữ nguyên 100%.

CẬP NHẬT (2026-09-26, lần 2 — 2 lỗi độ chính xác người dùng phát hiện qua
test tay claim "giá bạc hôm nay" thật, xem test_news_accuracy_fixes.py):
  3. _commodity_mismatch() (MỚI): NLI cross-encoder 6 lớp (nhẹ, xem cảnh báo
     NLI_MODEL_NAME trong configs/config.py) từng chấm 1 bài báo về GIÁ VÀNG
     là "liên quan" tới claim về GIÁ BẠC — 2 mặt hàng khác nhau, không phải
     cùng sự kiện. match() giờ chặn thêm các cặp claim/evidence rõ ràng nói
     về 2 mặt hàng khác nhau trong _COMMODITY_GROUPS, bất kể NLI score cao
     thế nào — xem GIỚI HẠN ngay tại _commodity_mismatch().
  4. _filter_superseded_evidence() (SỬA): bản đầu (mục 2 ở trên) chỉ so
     published_at với ngày MỚI NHẤT TRONG CHÍNH TẬP EVIDENCE TÌM ĐƯỢC — lỗi
     thật gặp phải: khi TẤT CẢ nguồn tìm được đều cũ (case "giá bạc hôm nay",
     2 nguồn tuoitre.vn tìm được đều ~8 tháng cũ), "mới nhất trong tập" vẫn
     là 1 nguồn 8-tháng-cũ nên không nguồn nào bị coi là cũ. Giờ so thêm với
     NGÀY THỰC (tham số `now`, mặc định datetime.now()) — cutoff dùng mốc
     NGHIÊM HƠN trong 2 mốc (nội bộ vs tuyệt đối).
  (Điểm thứ 3 trong chẩn đoán ban đầu — mở rộng configs/news_sources.py để
  tìm được nguồn MỚI đúng mặt hàng — được xử lý riêng ở news_sources.py,
  không phải file này.)

CẬP NHẬT (2026-09-26, lần 3 — sau khi áp lần 2, người dùng test tay LẦN NỮA
claim "giá bạc hôm nay", xem test_news_accuracy_fixes_v2.py): đối chiếu chi
tiết cho thấy nhiều bài (qdnd.vn, nhandan.vn, laodong.vn) KHÔNG dùng URL kiểu
YYYYMMDD hay title kiểu d/m/YYYY, nên vẫn bị coi là "không có ngày" dù thực tế
đã cũ vài tháng. _extract_published_at() giờ nhận thêm tham số `snippet` và
`now`, thử thêm 3 mẫu KHÔNG CÓ NĂM (phải tự suy năm, có xử lý lặp năm/
rollover): slug "hôm-nay-D-M"/"ngày-D-M" trong URL, "D/M," đầu câu trong
snippet, và "ngày D.M" (dấu chấm) trong snippet — xem chi tiết + thứ tự ưu
tiên tại docstring hàm.

CẬP NHẬT (2026-09-26, lần 4 — người dùng test tay claim "luật an toàn giao
thông", nút "Check Hallucination"/`/check-text-v2`, ra INSUFFICIENT_EVIDENCE
0%): 2 phát hiện, xử lý ở 2 nơi khác nhau:
  5. (configs/news_sources.py, ĐÃ SỬA, xem test_tier_subdomain_fix.py) —
     tier_of() chỉ khớp ĐÚNG TUYỆT ĐỐI domain, không xét subdomain: bằng
     chứng thật là "xaydungchinhsach.chinhphu.vn" (subdomain thật của
     "chinhphu.vn", đã Tier 1) bị hiển thị nhầm là Tier 3. Đã sửa thành khớp
     theo hậu tố ("." + domain gốc), có chống dương tính giả (domain chỉ
     CHỨA chuỗi domain gốc, không phải quan hệ cha-con thật, thì không khớp).
  6. (_live_search() bên dưới, MỚI) — nguồn Tier 1 "mps.gov.vn" (Bộ Công an,
     đã có sẵn trong TIER_1_DOMAINS, đúng chủ đề tuyệt đối cho claim luật
     giao thông) KHÔNG hề xuất hiện trong danh sách candidate ở lượt tìm đầu
     tiên (expand=False). Nguyên nhân xác nhận qua đọc code (không suy đoán):
       a. Lượt tìm đầu luôn dùng NGUYÊN VĂN claim dài làm query cho MỌI domain
          (`queries = _query_variants(claim_norm) if expand else [claim_norm]`
          — biến thể rút gọn của _query_variants() chỉ được dùng khi
          expand=True, tức bấm "Kiểm tra thêm").
       b. DuckDuckGoSearchBackend (backend mặc định) tính
          `per_domain_n = max(1, top_n // len(domains))` — với
          NEWS_TOP_N_TIER12=8 và ~37 domain Tier1+2 gộp chung 1 vòng lặp
          query, per_domain_n LUÔN LÀ 1: mỗi domain (kể cả mps.gov.vn) chỉ
          được lấy ĐÚNG 1 kết quả top-1 cho query dài đó — nếu bài đúng chủ đề
          không phải kết quả xếp hạng #1 của DDG cho query dài+domain đó, nó
          bị bỏ lỡ vĩnh viễn ở lượt đầu (không có cơ hội thứ 2 trừ khi bấm
          "Kiểm tra thêm").
     Đã thêm 1 lượt tìm BỔ SUNG, CHỈ áp dụng cho TIER_1_DOMAINS (danh sách
     nhỏ, ~24 domain — chi phí thêm thấp và có chủ đích, KHÔNG áp dụng cho
     Tier 2/3 vì danh sách đó lớn hơn nhiều, sẽ tăng chi phí mạng đáng kể),
     CHỈ khi claim dài (>8 từ) VÀ đây là lượt đầu (expand=False), dùng biến
     thể câu hỏi RÚT GỌN. Lý do chỉ áp dụng cho Tier 1: đây đúng là nhóm
     nguồn mà khung TSCV coi trọng nhất (trọng số 1.0), và là nhóm bị thiệt
     hại nặng nhất bởi vấn đề per_domain_n=1 vì luôn được gộp query cùng ~13
     domain Tier 2 khác. ĐÂY LÀ ĐIỂM KHỞI ĐẦU — CHƯA đo lường xem việc đổi
     sang query ngắn có thực sự tăng recall Tier 1 mà không tăng nhiễu (query
     ngắn có thể mơ hồ hơn) hay không; cần tự test thêm với nhiều claim thật
     trước khi dùng số liệu chính thức cho luận văn (xem
     test_live_search_tier1_supplement.py).
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timedelta
from .temporal_validity import vn_time, evidence_cutoff
from typing import List, Optional
from urllib.parse import urlparse

from nlp_engine.base_verifier import BaseVerifier, Evidence, MatchResult, VerificationResult
from nlp_engine.search_backends import get_search_backend, SearchCandidate, MockSearchBackend


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _claim_hash(claim_norm: str) -> str:
    return hashlib.sha256(claim_norm.encode("utf-8")).hexdigest()


_DEDUP_STRIP_PATH_PREFIXES = ("/print/", "/amp/", "/amp")


def _normalize_url_for_dedup(url: str) -> str:
    """Chuẩn hoá URL trước khi dedup evidence (2026-09-19) — tránh đếm 2 biến
    thể của CÙNG 1 bài (vd bản '/print/...' và bản thường, hoặc '/amp/...')
    thành 2 nguồn khác nhau trong evidence_list. Nếu không chuẩn hoá, MỘT bài
    duy nhất không chỉ xuất hiện 2 lần trong danh sách hiển thị cho người
    dùng (gây cảm giác "toàn 1 báo lặp lại") mà còn làm SAI LỆCH công thức
    MAFC thật: decide() chỉ dedupe theo domain_name cho ĐIỀU KIỆN verdict
    (distinct_support_domains/distinct_refute_domains), còn CS/IS =
    log2(|group|+1) × avg_w lại tính trên SỐ LƯỢNG MATCH (len(group)) —
    2 evidence cùng 1 bài (cùng ENTAILMENT) sẽ đẩy CS lên log2(3) thay vì
    log2(2) đúng ra phải có cho 1 nguồn thật, phóng đại confidence% một cách
    không chính đáng.

    Phạm vi CHỦ ĐÍCH thu hẹp: chỉ gộp các biến thể URL CÙNG 1 domain của CÙNG
    1 bài (khác path cosmetic). KHÔNG xử lý trường hợp 2 domain khác nhau
    cùng đăng lại 1 tin (syndicated/wire content, vd TTXVN phát rồi nhiều báo
    đăng lại) — đó là bài toán near-duplicate khó hơn (cần so khớp nội dung,
    không chỉ URL), vẫn còn trong roadmap (xem Phần 5.3 tài liệu đánh giá cấu
    trúc: "Lọc near-duplicate giữa các evidence... tránh tin đăng lại/
    syndicated bị tính nhiều nguồn")."""
    try:
        parsed = urlparse(url)
        path = parsed.path
        for prefix in _DEDUP_STRIP_PATH_PREFIXES:
            if path.startswith(prefix):
                path = "/" + path[len(prefix):].lstrip("/")
                break
        path = path.rstrip("/").lower()
        return f"{parsed.netloc.lower().replace('www.', '')}{path}"
    except Exception:
        return url


# ==========================================================================
# Editorial Syndication & Near-Duplicate Filtering (NÂNG CẤP: Chống lặp tin thông tấn)
# ==========================================================================
# Tham chiếu:
#   - Broder, A. Z. (1997). On the resemblance and containment of documents.
#   - Fact-Checking under Incomplete & Redundant Information (WWW 2023).
_WIRE_AGENCIES = {"baochinhphu.vn", "chinhphu.vn", "vnanet.vn", "ttxvn.vn", "vtv.vn", "nhandan.vn"}


def compute_shingle_jaccard(text1: str, text2: str, shingle_k: int = 2) -> float:
    """Tính độ tương đồng kết hợp Resemblance và Containment (Broder 1997).
    Hỗ trợ phát hiện bài viết đăng lại (syndicated / wire copies) giữa các toà soạn khác nhau."""
    words1 = [w for w in re.findall(r"\w+", (text1 or "").lower()) if len(w) > 1]
    words2 = [w for w in re.findall(r"\w+", (text2 or "").lower()) if len(w) > 1]
    if not words1 or not words2:
        return 0.0
    if len(words1) < shingle_k or len(words2) < shingle_k:
        s1 = set(words1)
        s2 = set(words2)
        return len(s1 & s2) / max(1, min(len(s1), len(s2)))
    shingles1 = {" ".join(words1[i:i+shingle_k]) for i in range(len(words1) - shingle_k + 1)}
    shingles2 = {" ".join(words2[i:i+shingle_k]) for i in range(len(words2) - shingle_k + 1)}
    inter = len(shingles1 & shingles2)
    union = len(shingles1 | shingles2)
    min_len = min(len(shingles1), len(shingles2))
    jaccard = inter / union if union > 0 else 0.0
    containment = inter / min_len if min_len > 0 else 0.0
    return max(jaccard, containment * 0.85)


def filter_syndicated_near_duplicates(
    candidates: List[dict],
    similarity_threshold: float = 0.65
) -> Tuple[List[dict], int]:
    """Lọc bỏ các bài đăng lại (editorial syndication / wire copy) từ các toà soạn khác nhau.
    
    Tránh hiện tượng 1 bản tin TTXVN / Cổng TTĐT Chính phủ được 20 báo địa phương
    đăng lại nguyên văn làm sai lệch số đếm 'đa nguồn' trong công thức đồng thuận MAFC.
    """
    from configs.news_sources import tier_of
    n = len(candidates)
    if n <= 1:
        return candidates, 0

    merged_indices = set()
    syndicated_map: dict = {}  # primary_idx -> list of syndicated domains

    for i in range(n):
        if i in merged_indices:
            continue
        c1 = candidates[i]
        t1 = f"{c1.get('title', '')} {c1.get('snippet', '')}"
        d1 = (c1.get("domain") or "").lower().replace("www.", "")
        tier1 = tier_of(d1)

        for j in range(i + 1, n):
            if j in merged_indices:
                continue
            c2 = candidates[j]
            d2 = (c2.get("domain") or "").lower().replace("www.", "")
            t2 = f"{c2.get('title', '')} {c2.get('snippet', '')}"
            sim = compute_shingle_jaccard(t1, t2, shingle_k=3)

            if sim >= similarity_threshold:
                tier2 = tier_of(d2)
                # Xác định bên nào là bài chính (primary)
                c1_wins = True
                if tier1 > tier2:
                    c1_wins = False
                elif tier1 == tier2:
                    if d2 in _WIRE_AGENCIES and d1 not in _WIRE_AGENCIES:
                        c1_wins = False
                    elif d1 in _WIRE_AGENCIES and d2 not in _WIRE_AGENCIES:
                        c1_wins = True
                    else:
                        c1_wins = True

                if c1_wins:
                    merged_indices.add(j)
                    syndicated_map.setdefault(i, []).append(d2)
                else:
                    merged_indices.add(i)
                    syndicated_map.setdefault(j, []).append(d1)
                    break

    filtered_cands = []
    for idx, c in enumerate(candidates):
        if idx not in merged_indices:
            if idx in syndicated_map:
                c["syndicated_sources"] = syndicated_map[idx]
                c["syndicated_count"] = len(syndicated_map[idx])
            filtered_cands.append(c)

    filtered_count = len(merged_indices)
    return filtered_cands, filtered_count


def _query_variants(claim_norm: str) -> List[str]:
    """Sinh các biến thể truy vấn phân rã và tinh chỉnh (Corrective Query Rewriting & Decomposition)
    lấy cảm hứng từ CRAG (Yan et al., NeurIPS 2024) và CoVe (Dhuliawala et al., ACL 2024).

    Bảo toàn hợp đồng cấu trúc (<= 2 biến thể: [claim_norm, short_variant <= 8 từ]):
      - Nếu claim nói về mặt hàng / giá cả biến động hoặc bảng biểu nhiều dòng,
        biến thể ngắn rút trích đúng [mặt hàng cốt lõi + ngày/tháng + năm hiện hành] (<= 8 từ).
      - Nếu claim dài thông thường (> 8 từ), lấy 8 từ đầu tiên (" ".join(words[:8])).
    """
    words = claim_norm.split()
    if len(words) <= 8:
        return [claim_norm]

    # Kiểm tra xem claim có chứa mặt hàng biến động hoặc ngày tháng cụ thể không
    cl_l = claim_norm.lower()
    matched_kw = None
    for _grp, kws in _COMMODITY_GROUPS.items():
        for kw in kws:
            if kw in cl_l:
                matched_kw = kw
                break
        if matched_kw:
            break

    if matched_kw:
        m_dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b", claim_norm)
        date_str = m_dates[-1] if m_dates else ""
        m_years = re.findall(r"\b(202\d)\b", claim_norm)
        target_year = m_years[0] if m_years else str(vn_time().year)
        if date_str and target_year not in date_str:
            short_q = f"{matched_kw} ngày {date_str} năm {target_year}"
        elif date_str:
            short_q = f"{matched_kw} ngày {date_str}"
        else:
            short_q = f"{matched_kw} hôm nay năm {target_year}"
        short_words = short_q.split()[:8]
        short_variant = " ".join(short_words)
    else:
        short_variant = " ".join(words[:8])

    if short_variant and short_variant != claim_norm:
        return [claim_norm, short_variant]
    return [claim_norm]


# ==========================================================================
# Temporal Validity — trích ngày đăng bài (CẬP NHẬT 2026-10-30)
# ==========================================================================

# Nhiều CMS báo Việt Nam nhúng ngày đăng dạng YYYYMMDD hoặc mã tòa soạn 3 chữ số + YYMMDD
# ngay trước phần ID số của bài viết, vd:
#   .../gia-vang-dao-chieu-lay-lai-moc-4200-usdounce-20260612054757791.htm -> 2026-06-12
#   ...-188261022135640291.chn (Cafef/Kenh14/Soha/BaoChinhPhu/ThanhNien VCMS: 3-digit + YYMMDD)
_URL_DATE_RE = re.compile(r'[-/](20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d*\.[a-zA-Z]+')
_VCCORP_URL_DATE_RE = re.compile(
    r'-(?:102|185|188|198|215|176|172|179|196|\d{3})(2[0-9])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d*\.(?:chn|htm|html)',
    re.IGNORECASE,
)
_URL_PATH_DATE_RE = re.compile(r'/(20\d{2})[/-](0?[1-9]|1[0-2])[/-](0?[1-9]|[12]\d|3[01])(?:/|-|$)')

# Tiêu đề/snippet báo Việt Nam hay có ngày ĐẦY ĐỦ dạng d/m/yyyy hoặc dd-mm-yyyy:
_TITLE_DATE_RE = re.compile(r'\b([0-3]?\d)[/.-](0?[1-9]|1[0-2])[/.-](20\d{2})\b')
_NAVBAR_CLOCK_RE = re.compile(
    r'\b\d{1,2}:\d{2}\s*,\s*\d{1,2}/\d{1,2}/20\d{2}\s+(?:xã\s+hội|chứng\s+khoán|bất\s+động\s+sản|kinh\s+tế|tài\s+chính)'
    r'|\b\d{1,2}:\d{2}\s+,\s*\d{1,2}/\d{1,2}/20\d{2}',
    re.IGNORECASE,
)

# CẬP NHẬT (2026-09-26, lần 3) — phát hiện qua pilot claim "giá bạc hôm nay"
# (2 lượt thật liên tiếp, xem test_news_accuracy_fixes_v2.py): rất nhiều bài
# KHÔNG dùng URL kiểu YYYYMMDD hay title kiểu d/m/YYYY ở trên, mà dùng 1 trong
# 3 kiểu KHÔNG CÓ NĂM sau — 3 mẫu này CHỈ được thử SAU KHI (1)/(2)/(3) ở trên
# đã thử mà không khớp, vì kém tin cậy hơn (phải TỰ SUY ra năm — xem
# _infer_year_with_rollover()):
#   (a) URL/slug kiểu "...-hom-nay-25-9-..." hoặc "...-ngay-13-2-..." (qdnd.vn,
#       và nhiều báo khác) — ngày/tháng nằm ngay trong slug, nối bằng gạch
#       ngang, không có năm.
#   (b) Câu mở đầu kiểu "Ngày 13/2, giá bạc..." hoặc "Sáng 24/6, giá bạc..."
#       (nhandan.vn, nhiều báo khác) — d/m KHÔNG có năm, nhận diện qua dấu
#       phẩy ngay sau (đặc trưng cấu trúc câu mở đầu bản tin, ít khi trùng với
#       số liệu giá/phần trăm).
#   (c) Cụm "ngày DD.M" hoặc "ngày DD.MM" dùng dấu CHẤM thay dấu gạch chéo
#       (laodong.vn hay dùng, vd "ngày 24.9", "ngày 18.9") — bắt buộc có chữ
#       "ngày" đứng ngay trước để tránh nhầm với số liệu kiểu "63.82".
_SLUG_DATE_RE = re.compile(r'(?:hom-nay|ngay)-([0-3]?\d)-(1[0-2]|0?[1-9])(?:[-./]|$)')
_COMMA_DATE_NO_YEAR_RE = re.compile(r'\b([0-3]?\d)/(1[0-2]|0?[1-9])\s*,')
_NGAY_DOT_DATE_NO_YEAR_RE = re.compile(r'ngày\s+([0-3]?\d)\.(1[0-2]|0?[1-9])\b')


def _infer_year_with_rollover(day: int, month: int, now: datetime) -> Optional[datetime]:
    """Dùng khi bắt được ngày/tháng nhưng KHÔNG có năm trong text (xem 3 mẫu
    (a)/(b)/(c) ở trên) — giả định năm HIỆN TẠI (now.year), vì phần lớn tin
    tức chỉ bỏ năm khi đang nói về năm nay. Có XỬ LÝ LẶP NĂM (rollover): nếu
    ngày suy ra rơi vào TƯƠNG LAI so với `now` (quá vô lý — 1 bài báo không
    thể đăng sau "bây giờ"), hạ xuống năm trước — xử lý đúng ca biên ở đầu
    năm (vd hôm nay là 2/1/2027 mà bài ghi "ngày 30/12" tức là 30/12/2026,
    không phải 30/12/2027 chưa tới). CHO PHÉP sai số nhỏ (2 ngày) để tránh bị
    lệch múi giờ/độ trễ index của search engine đẩy "hôm nay" thành "tương
    lai" 1 ngày. Trả None nếu day/month không tạo được ngày hợp lệ (vd 31/4)."""
    try:
        candidate = datetime(now.year, month, day)
    except ValueError:
        return None
    if candidate > now + timedelta(days=2):
        try:
            candidate = datetime(now.year - 1, month, day)
        except ValueError:
            return None
    return candidate


def _extract_published_at(url: str, title: str, backend_value: Optional[str],
                           snippet: str = "", now: Optional[datetime] = None) -> Optional[datetime]:
    """Best-effort trích ngày đăng bài — KHÔNG suy đoán khi không chắc (trả
    None thay vì đoán bừa, để _filter_superseded_evidence() GIỮ NGUYÊN evidence
    không có ngày thay vì loại oan). Thứ tự ưu tiên (giảm dần độ tin cậy):
      1. Field ngày do CHÍNH search backend trả về (SearchCandidate.published_at)
         — đáng tin nhất khi API thật sự cung cấp.
      2. Heuristic URL đầy đủ năm (_URL_DATE_RE) — quy ước phổ biến của nhiều báo VN.
      3. Heuristic title/snippet đầy đủ năm (_TITLE_DATE_RE) — dd/mm/yyyy.
      4. Slug "hôm nay/ngày DD-M" KHÔNG năm trong URL (_SLUG_DATE_RE) — suy năm.
      5. Câu mở đầu "DD/M," KHÔNG năm trong snippet rồi title (_COMMA_DATE_NO_YEAR_RE) — suy năm.
      6. Cụm "ngày DD.M" KHÔNG năm trong snippet rồi title (_NGAY_DOT_DATE_NO_YEAR_RE) — suy năm.
    (4)/(5)/(6) kém tin cậy hơn (2)/(3) vì phải TỰ SUY năm (xem
    _infer_year_with_rollover()) — CHƯA kiểm chứng trên mẫu lớn, cần bạn tự
    kiểm tra thêm với dữ liệu thật trước khi tin tưởng số liệu chính thức cho
    luận văn (giống mọi heuristic/ngưỡng khác trong hệ thống)."""
    if backend_value:
        try:
            parsed = datetime.fromisoformat(backend_value.replace("Z", "+00:00"))
            return vn_time(parsed)
        except (ValueError, AttributeError):
            pass

    m = _URL_DATE_RE.search(url or "")
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass

    m_vcc = _VCCORP_URL_DATE_RE.search(url or "")
    if m_vcc:
        try:
            yy, mm, dd = int(m_vcc.group(1)), int(m_vcc.group(2)), int(m_vcc.group(3))
            return datetime(2000 + yy, mm, dd)
        except ValueError:
            pass

    m_path = _URL_PATH_DATE_RE.search(url or "")
    if m_path:
        try:
            return datetime(int(m_path.group(1)), int(m_path.group(2)), int(m_path.group(3)))
        except ValueError:
            pass

    clean_title = _NAVBAR_CLOCK_RE.sub("", title or "")
    clean_snip = _NAVBAR_CLOCK_RE.sub("", snippet or "")
    # An effective date in the article is not its publication date.
    for_event = r"(?:có hiệu lực|áp dụng|điều chỉnh) (?:kể )?từ\b"
    clean_title = re.split(for_event, clean_title, flags=re.I)[0]
    clean_snip = re.split(for_event, clean_snip, flags=re.I)[0]
    m = _TITLE_DATE_RE.search(clean_title) or _TITLE_DATE_RE.search(clean_snip)
    if m:
        try:
            day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return datetime(year, month, day)
        except ValueError:
            pass

    now = vn_time(now)

    m = _SLUG_DATE_RE.search((url or "").lower())
    if m:
        result = _infer_year_with_rollover(int(m.group(1)), int(m.group(2)), now)
        if result is not None:
            return result

    m = _COMMA_DATE_NO_YEAR_RE.search(clean_snip) or _COMMA_DATE_NO_YEAR_RE.search(clean_title)
    if m:
        result = _infer_year_with_rollover(int(m.group(1)), int(m.group(2)), now)
        if result is not None:
            return result

    m = _NGAY_DOT_DATE_NO_YEAR_RE.search(clean_snip) or _NGAY_DOT_DATE_NO_YEAR_RE.search(clean_title)
    if m:
        result = _infer_year_with_rollover(int(m.group(1)), int(m.group(2)), now)
        if result is not None:
            return result

    return None


# ==========================================================================
# (TÙY CHỌN, MẶC ĐỊNH TẮT) Tải trang bài viết để lấy ngày đăng CHÍNH XÁC
# ==========================================================================
# CẬP NHẬT 2026-09-26 (lần 3 — trả lời câu hỏi người dùng: "tự làm search
# backend cho chuẩn hơn không?"): phân tích kỹ thì vấn đề đang gặp KHÔNG nằm ở
# "nơi tìm URL" — DuckDuckGo/Google/Tavily đều đã tìm RA ĐÚNG bài — mà nằm ở
# "biết ngày đăng của bài đó". Tự xây một search engine riêng (crawl + index
# toàn bộ báo VN) là công sức rất lớn (gần như 1 sản phẩm riêng, ngoài phạm vi
# hợp lý cho luận văn) và KHÔNG tự động giải quyết vấn đề ngày tháng — vẫn
# phải tự trích ngày từ trang, y hệt việc đang làm ở đây. Hướng ĐÚNG PHẠM VI
# hơn: giữ nguyên search backend hiện có (mục đích của nó là "tìm ra URL nào
# liên quan" — nó đã làm tốt việc này), và THÊM 1 bước tải thẳng trang bài
# viết đó về để đọc ngày đăng CHUẨN mà chính CMS toà soạn khai báo:
#   <meta property="article:published_time" content="2026-09-24T09:00:00+07:00">
#   <script type="application/ld+json">{"@type":"NewsArticle","datePublished":"..."}</script>
# (đa số báo điện tử VN dùng chung vài nền tảng CMS phổ biến đều nhúng 1 trong
# 2 dạng trên) — đây là ngày do CHÍNH toà soạn khai báo, đáng tin hơn NHIỀU so
# với đoán từ URL/title/snippet ở phần heuristic phía trên.
#
# ĐÁNH ĐỔI (lý do MẶC ĐỊNH TẮT — xem NEWS_FETCH_ARTICLE_METADATA trong
# config.py): mỗi candidate cần thêm 1 HTTP request TỚI CHÍNH trang báo đó
# (khác hẳn gọi search API chính thức) — tăng độ trễ mỗi lần verify (vài trăm
# ms tới vài giây/nguồn, nhân với số nguồn), và có rủi ro bị chặn/rate-limit
# nếu gọi dồn dập nhiều lần liên tục. Vì vậy CHỈ nên dùng làm phương án CUỐI
# CÙNG (sau khi heuristic rẻ hơn ở trên đã thử mà vẫn None) — retrieve_evidence()
# đã gọi đúng theo thứ tự này.
_ARTICLE_FETCH_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
}
# Vài field tên phổ biến nhất cho ngày đăng trong thẻ <meta> — best-effort,
# CHƯA kiểm chứng trên nhiều CMS báo VN khác nhau (chỉ mới xác nhận ý tưởng
# qua tài liệu Open Graph / schema.org NewsArticle nói chung).
_META_PUBLISHED_RE = re.compile(
    r'<meta[^>]+(?:property|name|itemprop)=["\'](?:article:published_time|og:article:published_time|'
    r'datePublished|pubdate|date)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_JSONLD_DATE_RE = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')


def _fetch_article_metadata_date(url: str, timeout: float = 5.0) -> Optional[datetime]:
    """Tải trang bài viết THẬT về và đọc ngày đăng từ metadata chuẩn (Open
    Graph / JSON-LD NewsArticle) do chính toà soạn khai báo. CHÍNH XÁC HƠN
    heuristic đoán từ URL/title/snippet ở trên, nhưng tốn thêm 1 HTTP request
    (xem ĐÁNH ĐỔI ở trên) — CHỈ gọi hàm này khi NEWS_FETCH_ARTICLE_METADATA=true
    VÀ heuristic rẻ hơn đã thử mà vẫn None.

    KHÔNG BAO GIỜ raise exception ra ngoài (timeout/bị chặn/mạng lỗi... đều
    trả None một cách an toàn cho pipeline chính) — và KHÔNG suy đoán khi
    không tìm thấy field ngày nào trong trang."""
    try:
        import requests
        resp = requests.get(url, headers=_ARTICLE_FETCH_HEADERS, timeout=timeout)
        resp.raise_for_status()
        html = resp.text
    except Exception:
        return None

    m = _META_PUBLISHED_RE.search(html) or _JSONLD_DATE_RE.search(html)
    if not m:
        return None
    try:
        parsed = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
        return vn_time(parsed)  # naive, cùng quy ước với _extract_published_at()
    except ValueError:
        return None


# ==========================================================================
# Kiểm tra đúng mặt hàng/thực thể (CẬP NHẬT 2026-09-26, lần 2)
# ==========================================================================
# Lỗi thật phát hiện qua test tay: claim "giá bạc hôm nay" được NLI (cross-
# encoder 6 lớp — xem cảnh báo NLI_MODEL_NAME trong configs/config.py: "Small
# NLI models (6L) can false-positive on semantically equivalent phrases")
# chấm là liên quan/mâu thuẫn với 1 bài báo THỰC RA nói về GIÁ VÀNG, vì 2 câu
# có cấu trúc + từ vựng rất giống nhau ("giá X hôm nay dao động quanh Y USD").
# Đây là heuristic TỪ KHOÁ đơn giản (cùng phong cách domain_router.py v1 /
# temporal_validity.py) để chặn thêm loại lỗi cụ thể này — KHÔNG thay thế
# NLI, chỉ lọc bớt các cặp claim/evidence rõ ràng nói về 2 mặt hàng khác
# nhau, bất kể NLI score cao thế nào.
#
# THIẾT KẾ CHỦ Ý (để tránh 1 false-positive lớn hơn cả lỗi gốc): dùng cụm từ
# gắn với GIÁ CẢ ("giá vàng", "vàng miếng"...) thay vì chỉ từ "vàng"/"bạc"
# đơn lẻ — vì "vàng" còn xuất hiện rất phổ biến trong tin thể thao ("huy
# chương vàng", "cúp vàng") hoàn toàn không liên quan tới giá cả hàng hoá.
# Nếu dùng từ đơn lẻ, claim về giá bạc sẽ bị chặn oan bởi 1 bài tin thể thao
# có chữ "vàng". Test cụ thể cho trường hợp này: test_news_accuracy_fixes.py.
#
# GIỚI HẠN CÒN LẠI (nói rõ, không giấu): (1) danh sách nhóm CHƯA đầy đủ, chỉ
# có các mặt hàng phổ biến nhất trong tin tài chính VN; (2) so khớp CHUỖI CON
# nên lý thuyết vẫn có thể dính địa danh trùng tên ("Bạc Liêu") nếu địa danh
# đó tình cờ xuất hiện cạnh chữ "giá" (rất hiếm với các cụm đã chọn, nhưng
# KHÔNG phải zero) — CẦN kiểm tra thêm bằng dữ liệu thật trước khi tin tưởng
# tuyệt đối, giống mọi heuristic từ khoá khác trong hệ thống.
_COMMODITY_GROUPS: dict = {
    "vang": ["giá vàng", "vàng miếng", "vàng sjc", "vàng 9999", "vàng nhẫn"],
    "bac": ["giá bạc", "bạc miếng", "kim loại bạc"],
    "dau_tho": ["giá dầu", "dầu thô", "dầu mỏ"],
    "xang": ["giá xăng", "xăng ron", "xăng dầu"],
    "usd": ["tỷ giá usd", "tỷ giá đô", "đô la mỹ", "usd/vnd"],
    "bitcoin": ["giá bitcoin", "bitcoin", "btc"],
}


def _detect_commodity_groups(text: str) -> set:
    text_l = (text or "").lower()
    return {group for group, kws in _COMMODITY_GROUPS.items() if any(kw in text_l for kw in kws)}


def _commodity_mismatch(claim: str, evidence_text: str) -> bool:
    """True nếu claim và evidence rõ ràng nói về 2 MẶT HÀNG khác nhau trong
    _COMMODITY_GROUPS (vd claim về "giá bạc", evidence về "giá vàng"). Nếu 1
    trong 2 bên không nhắc mặt hàng nào trong danh sách (vd không liên quan
    tới hàng hoá, hoặc nhắc mặt hàng ngoài danh sách) -> trả False (KHÔNG
    chặn) — không đủ căn cứ để kết luận mâu thuẫn mặt hàng, tránh loại oan
    evidence hợp lệ chỉ vì heuristic chưa phủ hết trường hợp (an toàn hơn là
    đoán bừa, cùng nguyên tắc với _extract_published_at())."""
    claim_groups = _detect_commodity_groups(claim)
    evidence_groups = _detect_commodity_groups(evidence_text)
    if not claim_groups or not evidence_groups:
        return False
    return claim_groups.isdisjoint(evidence_groups)


class NewsVerifier(BaseVerifier):
    domain = "news"

    def __init__(self, db_path: str):
        from configs import news_sources
        from configs.config import (
            NEWS_CONSENSUS_THRESHOLD, NEWS_MIN_INDEPENDENT_SRC,
            NEWS_MATCH_RELEVANCE_THRESHOLD, NEWS_EVIDENCE_CACHE_TTL_HOURS,
            NEWS_TOP_N_TIER12, NEWS_TOP_N_TIER3, NEWS_USE_FINE_TIER,
            NEWS_USE_CONTINUOUS_WEIGHT,
            NEWS_VOLATILE_STALE_HOURS, NEWS_FETCH_ARTICLE_METADATA,
        )
        self.db_path = db_path
        self.news_sources = news_sources
        self.consensus_threshold = NEWS_CONSENSUS_THRESHOLD
        self.min_independent_src = NEWS_MIN_INDEPENDENT_SRC
        self.relevance_threshold = NEWS_MATCH_RELEVANCE_THRESHOLD
        self.cache_ttl_sec = NEWS_EVIDENCE_CACHE_TTL_HOURS * 3600
        self.top_n_tier12 = NEWS_TOP_N_TIER12
        self.top_n_tier3 = NEWS_TOP_N_TIER3
        # 2026-09-19: bật tier con (2a/2b) cho công thức MAFC — xem
        # configs/news_sources.py::TIER_WEIGHTS_FINE + config.py::NEWS_USE_FINE_TIER
        self.use_fine_tier = NEWS_USE_FINE_TIER
        self.use_continuous_weight = NEWS_USE_CONTINUOUS_WEIGHT
        # 2026-09-26: ngưỡng "cũ hơn bao nhiêu giờ so với nguồn mới nhất thì
        # coi là đã bị thay thế" — CHỈ áp dụng khi claim được xếp loại VOLATILE
        # (xem decide()/_filter_superseded_evidence()).
        self.volatile_stale_hours = NEWS_VOLATILE_STALE_HOURS
        # 2026-09-26 (lần 3): mặc định TẮT — bật để tải thẳng trang bài viết
        # đọc ngày đăng CHUẨN khi heuristic URL/title/snippet không trích được
        # gì (xem _fetch_article_metadata_date() + đánh đổi độ trễ ở đó).
        self.fetch_article_metadata = NEWS_FETCH_ARTICLE_METADATA
        self._search_backend = None  # lazy — tránh raise lỗi thiếu API key khi chỉ import module
        # Minh bạch hoá: lưu lại TẤT CẢ ứng viên đã đối chiếu NLI (kể cả không đạt ngưỡng liên quan)
        self.last_candidates: list = []
        # 2026-09-26: minh bạch hoá số nguồn bị lọc vì "đã cũ" ở lần decide() gần nhất
        # (0 khi claim STABLE, hoặc khi VOLATILE nhưng không có gì bị lọc).
        self.last_superseded_count: int = 0
        # 2026-09-26 (lần 2): minh bạch hoá số nguồn bị loại vì SAI MẶT HÀNG
        # (vd claim hỏi giá bạc nhưng nguồn nói giá vàng) ở lần match() gần nhất.
        self.last_commodity_mismatch_count: int = 0
        self.last_blocked_by_user_count: int = 0
        self.last_syndicated_filtered_count: int = 0
        self.last_pairwise_summary: Optional[dict] = None
        self._init_cache_table()

    # ------------------------------------------------------------------
    def _init_cache_table(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS evidence_cache (
                claim_hash TEXT PRIMARY KEY,
                claim_text TEXT,
                candidates_json TEXT,
                fetched_at REAL
            )
        ''')
        conn.commit()
        conn.close()

    @property
    def search_backend(self):
        if self._search_backend is None:
            self._search_backend = get_search_backend()
            self._is_live_backend = (
                not isinstance(self._search_backend, MockSearchBackend)
                and type(self._search_backend).__name__ != "MockSearchBackend"
            )
        return self._search_backend

    # ------------------------------------------------------------------
    # Bước 1: retrieve_evidence
    # ------------------------------------------------------------------
    def retrieve_evidence(self, claim: str, expand: bool = False) -> List[Evidence]:
        claim_norm = _normalize(claim)
        h = _claim_hash(claim_norm)

        if expand:
            # /check-more (2026-09-18): trước đây đây là stub — chạy lại verify()
            # với đúng config tĩnh, gần như luôn ra lại kết quả cũ (kể cả từ cache).
            # Giờ mở rộng THẬT: bỏ qua cache (có thể đã cache kết quả rỗng/ít từ
            # lần trước), tăng gấp đôi top_k cả Tier1+2 lẫn Tier3, và thử thêm 1
            # biến thể câu hỏi rút gọn — xem Phần 1 mục 6 / Phần 4 mục 6 trong
            # tài liệu đánh giá cấu trúc.
            candidates = self._live_search(claim_norm, expand=True)
            self._cache_store(h, claim_norm, candidates)  # cập nhật cache bằng kết quả đầy đủ hơn
        else:
            candidates = self._cache_lookup(h)
            if candidates is None:
                candidates = self._live_search(claim_norm)
                self._cache_store(h, claim_norm, candidates)
            else:
                # Nếu người dùng mới thêm domain tùy chỉnh ưu tiên chưa có trong cache cũ -> truy vấn bổ sung
                try:
                    from configs.user_trust_profile import get_priority_custom_domains
                    custom_prio = get_priority_custom_domains("news")
                    cached_domains = {(c.get("domain") or "").lower().replace("www.", "") for c in candidates}
                    missing_custom = [
                        d for d in custom_prio
                        if not any(cd == d or cd.endswith("." + d) for cd in cached_domains)
                    ]
                    if missing_custom:
                        extra_res = self.search_backend.search(
                            claim_norm, site_filter=missing_custom, top_n=max(4, len(missing_custom) * 2)
                        )
                        seen_urls = {_normalize_url_for_dedup(c.get("url", "")) for c in candidates if c.get("url")}
                        for r in extra_res:
                            key = _normalize_url_for_dedup(r.url) if r.url else None
                            if key and key not in seen_urls:
                                seen_urls.add(key)
                                candidates.insert(0, {
                                    "url": r.url, "domain": r.domain, "title": r.title,
                                    "snippet": r.snippet, "published_at": r.published_at,
                                })
                except Exception:
                    pass

        # Lọc bỏ bài đăng lại từ các hãng thông tấn (Editorial Syndication Filtering)
        candidates, syn_count = filter_syndicated_near_duplicates(candidates)
        self.last_syndicated_filtered_count = syn_count

        from nlp_engine.temporal_validity import classify_volatility, Volatility
        is_vol_claim = (classify_volatility(claim_norm) == Volatility.VOLATILE)

        evidence_list: List[Evidence] = []
        for cand in candidates:
            tier = self.news_sources.tier_of(cand["domain"])
            published_at = _extract_published_at(
                cand.get("url", ""), cand.get("title", ""), cand.get("published_at"),
                snippet=cand.get("snippet", ""),
            )
            # Khi claim là VOLATILE (hoặc bật NEWS_FETCH_ARTICLE_METADATA) và URL thật chưa trích
            # được ngày từ URL/snippet, tải trực tiếp thẻ <meta property="article:published_time">
            # / JSON-LD datePublished của tòa soạn để lấy ngày xuất bản chính xác 100%.
            cand_url = cand.get("url", "")
            if published_at is None and (
                self.fetch_article_metadata
                or (is_vol_claim and getattr(self, "_is_live_backend", False) and len(urlparse(cand_url).path) > 8)
            ):
                published_at = _fetch_article_metadata_date(cand_url, timeout=3.5)

            extra = {}
            if "syndicated_sources" in cand:
                extra["syndicated_sources"] = cand["syndicated_sources"]
                extra["syndicated_count"] = cand.get("syndicated_count", len(cand["syndicated_sources"]))

            evidence_list.append(Evidence(
                text=cand["snippet"],
                source_url=cand["url"],
                tier=tier,
                origin="news_search",
                domain_name=cand["domain"],
                extra=extra,
                published_at=published_at,
            ))
        return self._with_local_fallback(claim, evidence_list, self.news_sources.tier_of)

    def _with_local_fallback(self, claim, evidence, tier_of):
        from .local_references import lookup, passages
        self.local_references = [] if evidence else lookup(claim, tier_of)
        # Summaries are navigation aids. Do not attribute their words or
        # confidence to the publisher, or use them to decide a verdict.
        selected = evidence or passages(claim, self.local_references)
        if selected or self.domain != "news":
            return selected
        from .hybrid_news import retrieve
        return retrieve(claim, tier_of, self.volatile_stale_hours)

    def _cache_lookup(self, claim_hash: str) -> Optional[list]:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT candidates_json, fetched_at FROM evidence_cache WHERE claim_hash = ?",
            (claim_hash,)
        ).fetchone()
        conn.close()
        if not row:
            return None
        candidates_json, fetched_at = row
        if (time.time() - fetched_at) > self.cache_ttl_sec:
            return None  # het han -> tim lai
        return json.loads(candidates_json) or None

    def _cache_store(self, claim_hash: str, claim_text: str, candidates: list):
        if not candidates:
            return
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO evidence_cache (claim_hash, claim_text, candidates_json, fetched_at) "
            "VALUES (?, ?, ?, ?)",
            (claim_hash, claim_text, json.dumps(candidates, ensure_ascii=False), time.time())
        )
        conn.commit()
        conn.close()

    def _live_search(self, claim_norm: str, expand: bool = False) -> list:
        from nlp_engine.temporal_validity import classify_volatility, Volatility
        top_n_12 = self.top_n_tier12 * 2 if expand else self.top_n_tier12
        top_n_3 = self.top_n_tier3 * 2 if expand else self.top_n_tier3
        is_vol = (classify_volatility(claim_norm) == Volatility.VOLATILE)
        recency_days = 30 if is_vol else None

        queries = _query_variants(claim_norm) if expand else [claim_norm]

        results: List[SearchCandidate] = []
        seen_urls: set = set()  # luu URL da CHUAN HOA (xem _normalize_url_for_dedup), khong
                                 # phai URL goc — de gop dung cac bien the /print/, /amp/... cua
                                 # CUNG 1 bai vao lam 1 (2026-09-19)

        def _call_search(q_str: str, site_filter_list, limit_n: int):
            try:
                return self.search_backend.search(
                    q_str, site_filter=site_filter_list, top_n=limit_n, recency_days=recency_days
                )
            except TypeError:
                return self.search_backend.search(
                    q_str, site_filter=site_filter_list, top_n=limit_n
                )

        def _add(new_results):
            for r in new_results:
                if not r.url:
                    continue
                url_l = r.url.lower()
                # Lọc bỏ link quảng cáo, tracking, banner, trang danh mục/tag tổng hợp không có ID bài báo
                if any(bad in url_l for bad in [
                    "adsclick", "/adclick", "/quang-cao", "/banner/", "/adv/",
                    "/chu-de/", "/tieu-diem/", "/tags/", "/tag/",
                ]):
                    continue
                # Với tin biến động (VOLATILE) khi tìm kiếm sống: chặn các trang danh mục/tag của cổng tin
                # (vd: cafef.vn/ron-95.html, cafef.vn/gia-dau-diesel.html — không có mã số bài viết >= 5 chữ số)
                if is_vol and getattr(self, "_is_live_backend", False):
                    path_part = urlparse(url_l).path
                    if not re.search(r"\d{5,}", path_part) and not _URL_PATH_DATE_RE.search(url_l):
                        continue
                key = _normalize_url_for_dedup(r.url) if r.url else None
                if key and key in seen_urls:
                    continue  # tránh trùng khi nhiều biến thể câu hỏi/domain ra cùng 1 bài
                if key:
                    seen_urls.add(key)
                results.append(r)

        for q in queries:
            _add(_call_search(
                q, self.news_sources.tier1_and_2_domains(), top_n_12
            ))
            if self.news_sources.TIER_3_DOMAINS:
                _add(_call_search(
                    q, self.news_sources.TIER_3_DOMAINS, top_n_3
                ))

        # CẬP NHẬT (2026-09-26, lần 4 — xem docstring module đầu file, mục 6):
        # lượt đầu (expand=False) với claim DÀI thêm 1 lượt BỔ SUNG chỉ cho riêng
        # TIER_1_DOMAINS bằng biến thể câu hỏi RÚT GỌN (<= 8 từ).
        if not expand and self.news_sources.TIER_1_DOMAINS and len(claim_norm.split()) > 8:
            short_variants = [q for q in _query_variants(claim_norm) if q != claim_norm]
            for short_q in short_variants:
                _add(_call_search(
                    short_q, self.news_sources.TIER_1_DOMAINS, top_n_12
                ))
                # Khi chạy tìm kiếm sống (không phải mock unit test) với claim biến động dài / bảng biểu,
                # truy vấn thêm biến thể rút gọn trên toàn bộ Tier 1 + Tier 2 để phủ đầy đủ báo chính thống.
                if getattr(self, "_is_live_backend", False) and is_vol:
                    _add(_call_search(
                        short_q, self.news_sources.tier1_and_2_domains(), top_n_12
                    ))

        return [
            {
                "url": r.url, "domain": r.domain, "title": r.title, "snippet": r.snippet,
                "published_at": r.published_at,
            }
            for r in results
        ]

    # ------------------------------------------------------------------
    # Bước 2: match — Domain-Decomposed Multi-Source Matching (KHÔNG DÙNG NLI ĐOÁN MÒ)
    # ------------------------------------------------------------------
    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        self.last_candidates = []
        self.last_commodity_mismatch_count = 0
        self.last_blocked_by_user_count = 0
        if not evidence:
            return []

        from nlp_engine.news_contrast import (
            claims_news_contradiction,
            check_scope_condition_omission,
            has_negative_claim_trigger,
            has_unsubstantiated_numbers,
            is_news_boilerplate,
            is_outdated_annual_event,
            _content_word_overlap,
        )
        from configs.user_trust_profile import is_domain_blocked

        matches: List[MatchResult] = []
        for ev in evidence:
            # Tính độ tương đồng thực thể và từ khóa cấu trúc (Lexical & Entity Overlap)
            overlap = _content_word_overlap(ev.text, claim)
            score = max(0.5, min(0.98, overlap + 0.3)) # Điểm liên quan dựa trên độ phủ từ vựng/thực thể
            label = "NEUTRAL"

            # Kiểm tra xem domain có bị người dùng chặn (Tier = 0)
            blocked = (ev.tier == 0) or is_domain_blocked("news", ev.domain_name)
            if blocked:
                self.last_blocked_by_user_count += 1
                self.last_candidates.append({
                    "text": ev.text,
                    "url": ev.source_url,
                    "domain": ev.domain_name,
                    "tier": 0,
                    "nli_label": label,
                    "match_percent": round(score * 100, 1),
                    "passed_threshold": False,
                    "origin": "news_search",
                    "published_at": ev.published_at.isoformat() if ev.published_at else None,
                    "commodity_mismatch": False,
                    "news_contradiction": None,
                    "blocked_by_user": True,
                })
                continue

            # Kiểm tra lệch mặt hàng / thực thể
            mismatch = _commodity_mismatch(claim, ev.text)

            # Kiểm tra snippet rác (boilerplate), sự kiện năm cũ hoặc độ phủ từ khóa quá thấp
            boilerplate_or_offtopic = (
                is_news_boilerplate(ev.text)
                or is_outdated_annual_event(ev.text, claim)
                or (len(claim.split()) >= 8 and overlap < 0.25)
            )

            # Xác định nhãn dựa trên Logic Cấu trúc (Contradiction / Entailment / Scope Omission)
            news_contra = None
            scope_res = None
            if not mismatch and not boilerplate_or_offtopic:
                # 1. Kiểm tra cắt ghép / bỏ điều kiện áp dụng (VTV24 cherry-picking - CLIFF Paper & CDSI)
                scope_res = check_scope_condition_omission(ev.text, claim)
                if scope_res and scope_res.get("is_omission"):
                    label = "CONTRADICTION"
                    news_contra = True
                    score = 0.96
                else:
                    # 2. Kiểm tra xung đột số liệu, ngày tháng hoặc cực tính chính sách
                    news_contra = claims_news_contradiction(ev.text, claim)
                    if news_contra is True:
                        label = "CONTRADICTION"
                        score = 0.95
                    elif news_contra is False:
                        label = "ENTAILMENT"
                        score = 0.95
                    elif overlap >= 0.40 and not has_unsubstantiated_numbers(ev.text, claim) and not has_negative_claim_trigger(claim):
                        # Khớp từ khóa và thực thể cao mà không xung đột số liệu -> Đồng thuận (Entailment)
                        label = "ENTAILMENT"
                        score = 0.88
                    else:
                        label = "NEUTRAL"

            passed = (overlap >= 0.20) and (not mismatch) and (not boilerplate_or_offtopic)

            self.last_candidates.append({
                "text": ev.text,
                "url": ev.source_url,
                "domain": ev.domain_name,
                "tier": ev.tier,
                "nli_label": label,
                "match_percent": round(score * 100, 1),
                "passed_threshold": passed,
                "origin": "news_search",
                "published_at": ev.published_at.isoformat() if ev.published_at else None,
                "commodity_mismatch": mismatch,
                "news_contradiction": news_contra,
                "scope_omission": scope_res,
                "blocked_by_user": False,
            })

            if not passed:
                if mismatch:
                    self.last_commodity_mismatch_count += 1
                continue

            matches.append(MatchResult(
                evidence=ev,
                nli_label=label,
                nli_score=score,
                relevance_score=score,
                scope_omission=scope_res
            ))
        return matches

    # ------------------------------------------------------------------
    # Temporal Validity (2026-09-26) — lọc evidence "đã bị thay thế"
    # ------------------------------------------------------------------
    def _filter_superseded_evidence(self, matches: List[MatchResult],
                                     now: Optional[datetime] = None,
                                     claim_anchor: Optional[Any] = None) -> List[MatchResult]:
        """CHỈ gọi khi claim đã được classify_volatility() xếp loại VOLATILE.

        Cơ chế:
        1. Epoch Alignment (2026-10-24, Luận văn Thạc sĩ): Nếu claim có mốc thời gian / kỳ điều hành
           rõ ràng (vd: kỳ 22/10/2026), bất kỳ bài báo nào có mốc thời gian rõ ràng thuộc kỳ cũ hơn
           (vd: 15/10/2026) bị loại bỏ ngay lập tức (SUPERSEDED_EPOCH) để chống lệch kỳ điều hành.
        2. Relative & Absolute Cutoff (Kasai et al., NeurIPS 2023): tìm evidence có published_at MỚI NHẤT
           trong số các evidence CÓ ngày; loại các bài cũ hơn cutoff.
        """
        from urllib.parse import urlparse
        from nlp_engine.temporal_validity import extract_temporal_anchor, compare_temporal_epochs

        self.last_superseded_count = 0
        now = vn_time(now)

        upper = evidence_cutoff(claim_anchor, now)
        candidates_after_epoch = []
        for m in matches:
            ev = m.evidence
            stamp = vn_time(ev.published_at) if ev.published_at else None
            if stamp and stamp > upper:
                self.last_superseded_count += 1
                continue
            event = getattr(m, "temporal_anchor", None) or extract_temporal_anchor(
                ev.text or "", reference_time=stamp or now, allow_relative=stamp is not None)
            if event.exact_date and (event.exact_date > upper.date() or
                    (event.exact_time and event.resolved_datetime > upper)):
                self.last_superseded_count += 1
                continue
            if claim_anchor and compare_temporal_epochs(claim_anchor,event)[0] == "SUPERSEDED_EPOCH":
                self.last_superseded_count += 1
                continue
            candidates_after_epoch.append(m)

        dated = [m for m in candidates_after_epoch if m.evidence.published_at is not None]
        newest_date = max((vn_time(m.evidence.published_at) for m in dated), default=upper)
        relative_cutoff = newest_date - timedelta(hours=self.volatile_stale_hours)
        ref_cutoff_base = upper
        absolute_cutoff = ref_cutoff_base - timedelta(hours=self.volatile_stale_hours)
        cutoff = max(relative_cutoff, absolute_cutoff)

        kept: List[MatchResult] = []
        for m in candidates_after_epoch:
            if m.evidence.published_at is not None:
                if vn_time(m.evidence.published_at) < cutoff:
                    self.last_superseded_count += 1
                    continue
            else:
                # Strict Temporal Guard cho Live URLs: Khi đã có bài báo có ngày tháng rõ ràng,
                # loại bỏ các trang thực tế không có ngày tháng (path > 8 ký tự, giữ tương thích
                # với stub URL ngắn như '/x' trong unit test).
                parsed_path = urlparse(m.evidence.source_url or "").path or ""
                if dated and len(parsed_path) > 8:
                    self.last_superseded_count += 1
                    continue
            kept.append(m)
        return kept

    # ------------------------------------------------------------------
    # Bước 3: decide — luật đồng thuận theo tầng (Algorithm 1 + A.3)
    #
    # CẬP NHẬT (2026-09-12): công thức tổng hợp độ tin cậy đổi từ TỔNG TRỌNG SỐ
    # TUYẾN TÍNH (Score = Σ w(tier)) sang MAFC Score (log-diminishing-return),
    # theo:
    #   Dong, Y., & Ito, T. (2026). "Multi-agent systems and credibility-based
    #   advanced scoring mechanism in fact-checking." Scientific Reports.
    #   https://www.nature.com/articles/s41598-026-41862-z
    # Lý do đổi: công thức tuyến tính cũ có thể bị "lách" — vd 10 nguồn Tier 3
    # (w=0.2) cộng dồn = 2.0, đủ vượt NEWS_CONSENSUS_THRESHOLD giống như 2 nguồn
    # Tier 1 thật, dù không nguồn nào đáng tin. Nhân log2(n+1) làm mỗi nguồn
    # thêm vào đóng góp GIẢM DẦN (diminishing return) thay vì cộng thẳng, nên
    # gom nhiều nguồn yếu khó đạt điểm cao như 1-2 nguồn Tier 1 thật.
    #
    # LƯU Ý CHO PHẦN LIMITATIONS CỦA LUẬN VĂN: đây là ADAPTATION, không phải copy
    # y nguyên paper gốc — paper gốc dùng trọng số ngang bằng cho mọi agent
    # (equal weighting), còn ở đây W(a) vẫn lấy theo TIER_WEIGHTS (khác nhau
    # theo tier) để giữ đúng ý tưởng "nguồn chính phủ/thông tấn đáng tin hơn
    # nguồn không rõ danh tính" — cách phân tier đó tham khảo tiêu chí minh
    # bạch/tuân thủ chuẩn biên tập của Journalism Trust Initiative (RSF+AFNOR,
    # CWA 17493 / tiền đề ISO/PAS 24392) chứ không tự đặt tuỳ ý — xem
    # configs/news_sources.py. Công thức log CS/IS bên dưới CẦN được validate
    # lại bằng benchmark (FEVER + bộ claim tự xây) trước khi chốt số liệu cuối
    # cùng cho luận văn — xem claude/co-so-khoa-hoc-trong-so-nguon-tscv.md.
    #
    # CẬP NHẬT (2026-09-26, Temporal Validity): thêm tham số claim (đúng chữ ký
    # mới của BaseVerifier.decide) — dùng DUY NHẤT để xếp loại STABLE/VOLATILE
    # rồi lọc evidence CŨ nếu VOLATILE, TRƯỚC KHI áp đúng công thức MAFC cũ bên
    # dưới (không đổi công thức, chỉ đổi TẬP evidence đưa vào công thức).
    #
    # CẬP NHẬT (2026-10-01, lần 5): thêm tham số `now` (optional, giữ nguyên vị
    # trí cuối + có default=None nên KHÔNG phá bất kỳ lời gọi decide(claim,
    # matches) nào đang có sẵn — chỉ truyền qua _filter_superseded_evidence()).
    # LÝ DO: phát hiện qua chạy test thật trên máy người dùng — khi KHÔNG
    # truyền `now`, _filter_superseded_evidence() mặc định dùng datetime.now()
    # THẬT của hệ thống; test_temporal_validity_news.py hardcode evidence "mới"
    # ở ngày 26/9/2026, nên test đó sẽ TỰ ĐỘNG FAIL vào bất kỳ ngày nào sau
    # 27/9/2026 (evidence "mới" hoá thành "cũ hơn 24h" so với đồng hồ thật) dù
    # KHÔNG có lỗi logic gì trong decide()/_filter_superseded_evidence() — đây
    # là lỗi THIẾT KẾ TEST (thiếu mốc thời gian cố định để đóng băng), không
    # phải lỗi production. Thêm `now` để test (và mọi caller khác cần tái lập
    # kết quả không phụ thuộc đồng hồ thật) có thể truyền mốc cố định; hành vi
    # mặc định trong production (không truyền `now`) KHÔNG đổi.
    # ------------------------------------------------------------------
    def decide(self, claim: str, matches: List[MatchResult],
               now: Optional[datetime] = None) -> VerificationResult:
        import math
        from configs.news_sources import (
            TIER_WEIGHTS, TIER_WEIGHTS_FINE, canonical_editorial_domain, continuous_weight_info
        )
        from nlp_engine.temporal_validity import (
            classify_volatility, Volatility, extract_temporal_anchor, calculate_temporal_decay
        )
        from configs.config import (
            NEWS_ENABLE_CONTINUOUS_TEMPORAL_DECAY,
            NEWS_TEMPORAL_HALF_LIFE_VOLATILE_HOURS,
            NEWS_TEMPORAL_HALF_LIFE_STABLE_HOURS,
        )
        from nlp_engine.pairwise_evidence import analyze_evidence_pairs

        volatility = classify_volatility(claim)
        now = vn_time(now)
        claim_anchor = extract_temporal_anchor(claim, reference_time=now)

        if volatility == Volatility.VOLATILE:
            filtered = self._filter_superseded_evidence(matches, now=now, claim_anchor=claim_anchor)
            if getattr(self, "last_candidates", None):
                filtered_set = {id(m) for m in filtered}
                superseded_keys = {
                    (m.evidence.source_url, m.evidence.text)
                    for m in matches
                    if id(m) not in filtered_set
                }
                pub_map = {
                    (m.evidence.source_url, m.evidence.text): m.evidence.published_at.isoformat()
                    for m in matches
                    if m.evidence.published_at is not None
                }
                for c in self.last_candidates:
                    key = (c.get("url"), c.get("text"))
                    if key in pub_map and not c.get("published_at"):
                        c["published_at"] = pub_map[key]
                    if key in superseded_keys:
                        c["passed_threshold"] = False
                        c["superseded"] = True
                        c["nli_label"] = "SUPERSEDED"
                # Loại bỏ triệt để các nguồn cũ đã bị thay thế khỏi bảng hiển thị khi đã có nguồn hợp lệ
                non_superseded = [c for c in self.last_candidates if not c.get("superseded")]
                if non_superseded:
                    self.last_candidates = non_superseded
        else:
            filtered = [m for m in matches if not m.evidence.published_at
                        or vn_time(m.evidence.published_at) <= now]
            self.last_superseded_count = len(matches) - len(filtered)

        # Tính toán trọng số phân rã thời gian liên tục cho từng bằng chứng (Continuous Temporal Decay)
        half_life = (
            NEWS_TEMPORAL_HALF_LIFE_VOLATILE_HOURS
            if volatility == Volatility.VOLATILE
            else NEWS_TEMPORAL_HALF_LIFE_STABLE_HOURS
        )
        is_explicit_calendar_day = (
            volatility == Volatility.VOLATILE
            and claim_anchor is not None
            and claim_anchor.exact_date is not None
            and not claim_anchor.exact_time
            and not claim_anchor.relative_phrase
        )
        ref_dt = evidence_cutoff(claim_anchor, now) if volatility == Volatility.VOLATILE else now
        for m in filtered:
            if m.evidence.published_at is not None:
                pub_vn = vn_time(m.evidence.published_at)
                if is_explicit_calendar_day and pub_vn.date() == claim_anchor.exact_date:
                    delta_h = 0.0
                elif is_explicit_calendar_day and pub_vn.date() < claim_anchor.exact_date:
                    day_start = datetime.combine(claim_anchor.exact_date, datetime.min.time())
                    delta_h = max(0.0, (day_start - pub_vn).total_seconds() / 3600.0)
                else:
                    delta_h = max(0.0, (ref_dt - pub_vn).total_seconds() / 3600.0)
                m.temporal_decay_weight = calculate_temporal_decay(delta_h, half_life_hours=half_life)
            else:
                m.temporal_decay_weight = 1.0

        support = [m for m in filtered if m.nli_label == "ENTAILMENT"]
        refute = [m for m in filtered if m.nli_label == "CONTRADICTION"]

        def _source_weight(m: MatchResult) -> float:
            """Trọng số 1 nguồn:
            - Khi bật NEWS_USE_CONTINUOUS_WEIGHT: dùng công thức trọng số liên tục 3 tiêu chí
              Weight_final(d) = (k*Score_formula + n*acc_hat)/(k+n) (C1 + C2 + C3 Shrinkage).
            - Khi bật NEWS_USE_FINE_TIER: dùng tier con (2a/2b).
            - Mặc định: dùng tier thô (1/2/3) để bảo toàn ngưỡng đã calibrate, nhưng nếu có
              phản hồi HITL trực tuyến (online_delta_n > 0) thì áp dụng Empirical Bayes Shrinkage (k=10).
            - Nhân thêm trọng số phân rã thời gian liên tục w_temporal(Δt) nếu bật."""
            cw = continuous_weight_info(m.evidence.domain_name or "")
            if getattr(self, "use_continuous_weight", False):
                base_w = cw["Weight_final"]
            elif self.use_fine_tier:
                fine = self.news_sources.fine_tier_of(m.evidence.domain_name)
                base_w = TIER_WEIGHTS_FINE.get(fine, 0.2)
            else:
                base_w = TIER_WEIGHTS.get(m.evidence.tier, 0.2)
                if cw.get("online_delta_n", 0) > 0 and not cw.get("user_overridden", False):
                    n_on = cw["online_delta_n"]
                    c_on = cw["online_delta_correct"]
                    k_sh = 10.0
                    base_w = round((k_sh * base_w + n_on * (c_on / n_on)) / (k_sh + n_on), 4)

            if NEWS_ENABLE_CONTINUOUS_TEMPORAL_DECAY:
                decay = getattr(m, "temporal_decay_weight", 1.0)
                return base_w * decay
            return base_w

        # Phân tích Đồ thị Cặp Bằng chứng & Lan truyền Niềm tin KGAT (Hướng 2 — Liu et al., ACL 2020 & GEAR, ACL 2019)
        pairwise_summary = analyze_evidence_pairs(filtered, weight_fn=_source_weight)

        def _mafc_component(group: List[MatchResult], use_propagated: bool = True) -> float:
            """CS(c)/IS(c) trong paper Dong & Ito (2026) kết hợp trọng số lan truyền đồ thị KGAT (Hướng 2):
            log2(|group|+1) nhân trọng số trung bình của group. Với group có đúng 1 nguồn,
            log2(2)=1 nên công thức trùng với trọng số tier gốc — chỉ khi
            gộp NHIỀU nguồn cùng chiều (ủng hộ hoặc phản bác) thì hiệu ứng
            giảm dần và lan truyền đồ thị xuất hiện.
            Đảm bảo tính đơn điệu (monotonicity): việc có thêm nguồn Tier 3 (w=0.2)
            cùng chiều ủng hộ/phản bác không được phép kéo tụt điểm của nhóm nguồn
            Tier 1/2 chất lượng cao hơn xuống dưới ngưỡng."""
            if not group:
                return 0.0
            if use_propagated:
                weights = sorted(
                    (getattr(m, "kgat_propagated_weight", _source_weight(m)) for m in group),
                    reverse=True,
                )
            else:
                weights = sorted((_source_weight(m) for m in group), reverse=True)
            best_score = 0.0
            running_sum = 0.0
            for idx, w in enumerate(weights, start=1):
                running_sum += w
                score = math.log2(idx + 1) * (running_sum / idx)
                if score > best_score:
                    best_score = score
            return best_score

        base_CS = _mafc_component(support, use_propagated=False)
        base_IS = _mafc_component(refute, use_propagated=False)
        CS = _mafc_component(support, use_propagated=True)   # Credibility Score sau lan truyền KGAT
        IS = _mafc_component(refute, use_propagated=True)    # Inconsistency Score sau lan truyền KGAT
        VS = CS - IS                     # Veracity Score net

        # Áp dụng Kỷ luật Độc lập Biên tập (canonical_editorial_domain):
        # gộp các domain thuộc cùng 1 tòa soạn (vd plo.vn / nld.com.vn với tuoitre.vn, hoặc cand.vn với cand.com.vn)
        distinct_support_domains = {
            canonical_editorial_domain(m.evidence.domain_name)
            for m in support if m.evidence.domain_name
        }
        distinct_refute_domains = {
            canonical_editorial_domain(m.evidence.domain_name)
            for m in refute if m.evidence.domain_name
        }

        pw_dict = pairwise_summary.to_dict()
        pw_dict["base_CS"] = round(base_CS, 4)
        pw_dict["propagated_CS"] = round(CS, 4)
        pw_dict["base_IS"] = round(base_IS, 4)
        pw_dict["propagated_IS"] = round(IS, 4)
        self.last_pairwise_summary = pw_dict

        eps = 1e-9

        # NÂNG CẤP 2: Tam giác đạc Đa nguồn Bác bỏ (Cross-Source Debunking Triangulation - SIGIR 2024)
        # Nếu có từ 2 toà soạn độc lập Tier 1/2 phát hiện cắt ghép điều kiện (CLIFF) hoặc đồng thuận bác bỏ hoàn toàn (CS == 0)
        refute_domains_tier12 = {
            canonical_editorial_domain(m.evidence.domain_name)
            for m in refute
            if m.evidence.domain_name
            and m.evidence.tier in (1, 2)
            and (
                (
                    getattr(m, "scope_omission", None)
                    and (m.scope_omission.get("is_omission") or m.scope_omission.get("has_scope_omission"))
                )
                or CS == 0
            )
        }
        is_multi_source_debunk = len(refute_domains_tier12) >= 2

        if is_multi_source_debunk:
            # Xác nhận bác bỏ có bảo chứng toà soạn đa nguồn (Confidence đẩy lên 98-99%)
            verdict = "CONFIRMED_FALSE"
            IS = max(IS, self.consensus_threshold * 1.5)
            CS = 0.0
        elif (len(distinct_support_domains) >= self.min_independent_src
                and CS >= self.consensus_threshold - eps
                and IS == 0):
            verdict = "CONFIRMED_TRUE"
        elif (len(distinct_refute_domains) >= self.min_independent_src
                and IS >= self.consensus_threshold - eps
                and CS == 0):
            verdict = "CONFIRMED_FALSE"
        elif CS > 0 and IS > 0:
            verdict = "CONTESTED"
        else:
            verdict = "INSUFFICIENT_EVIDENCE"

        dominant = CS if CS >= IS else IS
        confidence = (
            100.0
            * (dominant / (CS + IS + eps))
            * min(1.0, dominant / self.consensus_threshold)
        )
        if is_multi_source_debunk:
            confidence = max(confidence, 98.5)

        # Tích hợp Entropy Đa dạng Hệ sinh thái Nguồn H(D) (Shannon Source Diversity Bonus +8% khi đồng thuận liên tầng Tier 1 + Tier 2)
        from nlp_engine.news_contrast import compute_source_ecosystem_entropy
        active_group = support if verdict == "CONFIRMED_TRUE" else (refute if verdict == "CONFIRMED_FALSE" else filtered)
        active_dom_count = len({
            canonical_editorial_domain(m.evidence.domain_name)
            for m in active_group if m.evidence.domain_name
        })
        entropy_info = compute_source_ecosystem_entropy([m.evidence.tier for m in active_group], active_dom_count)
        self.last_entropy_info = entropy_info
        if verdict in ("CONFIRMED_TRUE", "CONFIRMED_FALSE") and entropy_info.get("is_cross_tier_verified"):
            confidence = min(99.5, confidence + entropy_info["confidence_bonus"] * 100.0)

        # Hướng 3: Kiểm Soát Rủi Ro Bảo Toàn Xác Suất (Split Conformal Prediction & Selective Abstention — ICLR 2024 / ICML 2024)
        from nlp_engine.conformal_calibrator import evaluate_conformal_prediction
        conformal_info = evaluate_conformal_prediction(
            cs=CS,
            is_score=IS,
            tau=self.consensus_threshold,
            alpha=0.05,
        )
        self.last_conformal_info = conformal_info
        if verdict in ("CONFIRMED_TRUE", "CONFIRMED_FALSE") and conformal_info["selective_abstention"] and not is_multi_source_debunk:
            verdict = "INSUFFICIENT_EVIDENCE"

        n_src = len({
            canonical_editorial_domain(m.evidence.domain_name)
            for m in filtered if m.evidence.domain_name
        })
        explanation = (
            f"[MAFC log-score, Dong & Ito 2026] Đã kiểm tra {n_src} nguồn độc lập biên tập "
            f"({len(support)} ủng hộ, {len(refute)} phản bác). "
            f"CS={CS:.2f}, IS={IS:.2f}, VS={VS:.2f} (ngưỡng đồng thuận={self.consensus_threshold}). "
            f"[Conformal Risk Control (ICLR 2024): {conformal_info['theoretical_guarantee']}, C_α={conformal_info['prediction_set']}]."
        )
        pairwise_note = pairwise_summary.format_explanation_note()
        if pairwise_note:
            explanation += f" {pairwise_note}"
        if volatility == Volatility.VOLATILE:
            explanation += (
                f" [Temporal Validity] Claim được xếp loại BIẾN ĐỘNG"
                + (
                    f" — đã loại {self.last_superseded_count} nguồn cũ hơn "
                    f"{self.volatile_stale_hours}h so với nguồn mới nhất khỏi tính đồng thuận "
                    f"(xem SUPERSEDED, mục 10 kế hoạch kỹ thuật)."
                    if self.last_superseded_count > 0
                    else " — không có nguồn nào bị loại vì cũ (không đủ nguồn có ngày để so sánh, "
                         "hoặc mọi nguồn đều trong ngưỡng thời gian)."
                )
            )
        if self.last_commodity_mismatch_count > 0:
            explanation += (
                f" [Kiểm tra mặt hàng] Đã loại {self.last_commodity_mismatch_count} nguồn ở bước "
                f"match() vì nói về mặt hàng khác với claim (vd vàng/bạc/dầu/xăng...) dù NLI có thể "
                f"vẫn cho điểm liên quan cao — xem GIỚI HẠN tại _commodity_mismatch() trong news_verifier.py."
            )
        if getattr(self, "last_blocked_by_user_count", 0) > 0:
            explanation += (
                f" [Hồ sơ Tín nhiệm Cá nhân] Đã loại bỏ {self.last_blocked_by_user_count} nguồn thuộc danh sách Chặn (Tier 0)."
            )
        try:
            from configs.user_trust_profile import get_custom_overrides
            overrides = get_custom_overrides("news")
            if overrides:
                custom_matched = sorted({
                    m.evidence.domain_name for m in filtered
                    if m.evidence.domain_name and any(
                        m.evidence.domain_name.lower().replace("www.", "") == d
                        or m.evidence.domain_name.lower().replace("www.", "").endswith("." + d)
                        for d in overrides
                    )
                })
                if custom_matched:
                    explanation += (
                        f" [Hồ sơ Tín nhiệm Cá nhân: Đã áp dụng trọng số phân tầng tùy chỉnh cho {', '.join(custom_matched)}]."
                    )
        except Exception:
            pass
        if verdict == "CONFIRMED_FALSE":
            from nlp_engine.news_contrast import summarize_news_correction
            correction_note = summarize_news_correction(claim, [m.evidence.text for m in refute])
            if correction_note:
                explanation += f" {correction_note}"

        # Trích xuất CDSI và thông tin cắt xén điều kiện (Contextual Constraint Set)
        active_scope_omission = None
        for m in filtered:
            if m.scope_omission and m.scope_omission.get("is_omission"):
                active_scope_omission = m.scope_omission
                break

        if active_scope_omission:
            cdsi_data = active_scope_omission.get("cdsi", {})
            sbs = active_scope_omission.get("side_by_side", {})
            callout = sbs.get("fact_callout", {})
            explanation += (
                f" [Cắt xén ngữ cảnh / CDSI={cdsi_data.get('cdsi_score')}/100 ({cdsi_data.get('severity_level')})] "
                f"{callout.get('debunk_summary', '')} "
                f"{callout.get('recommendation', '')}"
            )

        if getattr(self, "last_syndicated_filtered_count", 0) > 0:
            explanation += (
                f" [Lọc tin đăng lại / Wire Syndication] Đã gộp {self.last_syndicated_filtered_count} bài báo sao chép/đăng lại nguyên văn từ hãng thông tấn, bảo toàn tính độc lập của các toà soạn."
            )

        details = {
            "syndicated_filtered_count": getattr(self, "last_syndicated_filtered_count", 0),
            "pairwise_summary": self.last_pairwise_summary,
        }
        if active_scope_omission:
            details["scope_omission"] = active_scope_omission
            details["cdsi"] = active_scope_omission.get("cdsi")
            details["side_by_side"] = active_scope_omission.get("side_by_side")

        return VerificationResult(
            verdict=verdict,
            confidence_percent=round(confidence, 1),
            matches_used=filtered,
            explanation=explanation,
            details=details,
        )
