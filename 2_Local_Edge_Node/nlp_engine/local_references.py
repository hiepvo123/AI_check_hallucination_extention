"""Offline subject index. Entries are editorial summaries, never verbatim quotes."""
import re
import json
from functools import lru_cache
from pathlib import Path
import unicodedata
from urllib.parse import urlsplit

from .base_verifier import Evidence

PORTAL = "https://xaydungchinhsach.chinhphu.vn/"
DECREE = PORTAL + "toan-van-nghi-dinh-168-2024-nd-cp-quy-dinh-xu-phat-vi-pham-hanh-chinh-ve-trat-tu-atgt-duong-bo-119241231164556785.htm"
IDENTITY = PORTAL + "toan-van-luat-can-cuoc-119240130064813615.htm"

# All patterns in a group must match. Never match on the claimed penalty.
TRAFFIC = {
    "0": r"vượt đèn đỏ|không chấp hành hiệu lệnh của đèn",
    "1": r"đi ngược chiều",
    "2": r"điện thoại",
    "3": r"mũ bảo hiểm",
    "4": r"lạng lách|đánh võng",
    "5": r"nồng độ cồn.*(?:chưa|không) vượt quá 50\b",
    "6": r"nồng độ cồn.*vượt quá 50\b.*đến 80\b",
    "7": r"nồng độ cồn.*(?<!chưa )(?<!không )vượt quá 80\b",
}

DOCUMENTS = [
    (r"lãi suất", r"điều 468|luật dân sự",
     "https://congbao.chinhphu.vn/tai-ve-van-ban-so-91-2015-qh13-18397-12968?format=pdf",
     "Điều 468 Bộ luật Dân sự 2015 giới hạn lãi suất vay theo thỏa thuận ở 20%/năm, trừ khi luật liên quan quy định khác."),
    (r"nghỉ hưu", r"điều 169|luật lao động",
     "https://datafiles.chinhphu.vn/cpp/files/vbpq/2026/02/18-vbhn-vpqh.pdf#page=62",
     "Điều 169 Bộ luật Lao động 2019 quy định lộ trình tuổi nghỉ hưu trong điều kiện bình thường đạt 62 tuổi với nam năm 2028 và 60 tuổi với nữ năm 2035."),
    (r"căn cước", r"khai sinh|dưới 0?6 tuổi",
     IDENTITY, "Luật Căn cước cho phép người đại diện làm thủ tục cấp thẻ cho trẻ dưới 6 tuổi liên thông với đăng ký khai sinh nếu trẻ chưa đăng ký khai sinh."),
    (r"định danh cá nhân", r"chữ số|dãy số",
     IDENTITY, "Theo Luật Căn cước, số định danh cá nhân được lập từ 12 chữ số cho mỗi công dân Việt Nam."),
    (r"học phí", r"công lập|học sinh|mầm non",
     PORTAL+"bo-chinh-tri-quyet-dinh-mien-hoc-phi-cho-hoc-sinh-pho-thong-cong-lap-11925022817591807.htm",
     "Chủ trương miễn học phí từ năm học 2025–2026 áp dụng cho học sinh công lập từ mầm non đến hết trung học phổ thông."),
    (r"metro số 1", r"bến thành|suối tiên",
     "https://tphcm.chinhphu.vn/chinh-thuc-van-hanh-metro-so-1-101241222121342133.htm",
     "Tuyến metro số 1 Bến Thành – Suối Tiên bắt đầu vận hành thương mại ngày 22/12/2024."),
    (r"\bsởi\b", r"tiêm chủng|vắc.xin|tiêm phòng",
     "https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/6/10-byt.pdf#page=3",
     "Thông tư 10/2024/TT-BYT liệt kê vắc xin phòng sởi cho trẻ em trong lịch tiêm chủng."),
]


def lookup(claim, tier_of):
    """Return source-linked notes only for unambiguous, non-live topics."""
    text = " ".join(unicodedata.normalize("NFC", claim).casefold().split())
    if re.search(r"\bhôm nay\b|hiện hành|mới nhất|vừa qua|tuần này", text):
        return []
    notes = [(url, summary, a) for a, b, url, summary in DOCUMENTS
             if re.search(a, text) and re.search(b, text)]
    bike = bool(re.search(r"\b(?:xe máy|mô tô|xe gắn máy)\b", text))
    car = bool(re.search(r"\bô tô\b", text))
    if (bike or car) and not re.search(r"cao tốc|tai nạn|xe đạp|nghị định (?!168\b)", text):
        topics = [key for key, pattern in TRAFFIC.items() if re.search(pattern, text)]
        if topics and (bike or topics != ["3"]):
            key = "overview"
            if bike != car and len(topics) == 1:
                key = ("7." if bike else "6.") + topics[0]
            notes.append((DECREE, "Nghị định 168/2024/NĐ-CP, Điều 6 và 7 về xử phạt người điều khiển ô tô, xe máy.", key))
    found = []
    for url, summary, key in notes:
        domain = urlsplit(url).hostname
        tier = tier_of(domain)
        if tier and not any(e.source_url == url for e in found):
            found.append(Evidence(text=summary, source_url=url, tier=tier,
                                  origin="local_summary", domain_name=domain, extra={"key":key}))
    return found


@lru_cache(maxsize=1)
def _index():
    path = Path(__file__).resolve().parents[1] / "datasets/public_sources.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf8"))


def passages(claim, references):
    # Multi-topic claims require decomposition before a local document can vote.
    if len(references) != 1 or re.search(r"[,;]\s*(?:còn|nhưng|và|trong khi)\b", claim, re.I):
        return []
    ref = references[0]
    doc = _index().get(ref.source_url, {})
    key = ref.extra["key"]
    parts = doc.get("excerpts", {}).get(key)
    if not parts:
        return []
    if ref.source_url == DECREE:
        if re.search(r"tịch thu|tái phạm|trừ|ưu tiên|khẩn cấp|tước|trừ điểm|xe cứu|chở người|năm 202[0-3]", claim, re.I):
            return []
        article = key.split(".")[0]
        vehicle = "xe máy" if article == "7" else "ô tô"
        heading = f"Nghị định 168/2024/NĐ-CP, Điều {article} ({vehicle})"
    else:
        heading = ""
    return [Evidence(text=" ".join([heading, *parts]).strip(), source_url=ref.source_url,
                     tier=ref.tier, domain_name=ref.domain_name, origin="public_archive",
                     extra={"sha256":doc["sha256"], "fetched":doc["fetched"], "excerpts":parts})]
