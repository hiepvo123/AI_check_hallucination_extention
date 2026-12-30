"""Conservative comparisons with reviewed public records, independent of evaluation files."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .temporal_validity import vn_time


@lru_cache(maxsize=1)
def records():
    path = Path(__file__).resolve().parents[1] / "datasets/dated_records.json"
    return json.loads(path.read_text(encoding="utf8"))


def interest(s, facts):
    if "điều 468" not in s or "lãi suất" not in s or re.search(
            r"ngân hàng|quá hạn|theo tháng|/tháng|lãi kép|tổ chức tín dụng|hình sự|không áp dụng",s):
        return None
    if not re.search(r"tối đa|vượt quá|trần|tranh chấp|được phép lên đến",s):
        return None
    parts = re.split(r",?\s+và\s+trường hợp",s)
    outcomes = []
    for part in parts:
        values = re.findall(r"(\d+(?:[.,]\d+)?)\s*%\s*/\s*năm",part)
        if len(values) != 1 or part.count("%") != 1:
            return None
        target = facts["ceiling"]
        if "tranh chấp" in part:
            if not re.search(r"không (?:xác định|ghi) rõ",part):
                return None
            target *= facts["dispute_fraction"]
        elif "khoản 2" in part or ("vượt quá" in part and "không được vượt quá" not in part and "không vượt quá" not in part):
            return None
        outcomes.append(float(values[0].replace(",",".")) == target)
    return all(outcomes)


def retirement(s, facts):
    if "điều 169" not in s or "nghỉ hưu" not in s or re.search(
            r"sớm|muộn|nặng nhọc|suy giảm|độc hại|không|trước tuổi|năm 2026",s):
        return None
    if "đều bằng nhau" in s and "nam" in s and "nữ" in s:
        return facts["nam"][0] == facts["nữ"][0]
    checks = []
    for part in re.split(r"\s+và\s+|,\s*",s):
        ages = re.findall(r"\b(\d{2}) tuổi",part)
        if not ages:
            continue
        people = [k for k in facts if re.search(r"\b"+k+r"\b",part)]
        if len(people)!=1 or len(ages)!=1:
            return None
        age,year = facts[people[0]]
        years = re.findall(r"năm (\d{4})",part)
        if years and int(years[0]) != year:
            return None
        checks.append(int(ages[0]) == age)
    return all(checks) if checks else None


def compare(key,s,facts,day):
    if re.search(r"\b(?:ngoại trừ|giả sử|có phải|không phải|dự thảo|phủ nhận)\b|\?",s):
        return None
    if key=="cc2" and "cấm cấp" in s and "không cấm" not in s and "không nghiêm cấm" not in s:
        m = re.search(r"dưới (\d+) tuổi",s)
        if m and 0<int(m[1])<=facts["optional_until"] and ("toàn quốc" in s or "luật căn cước" in s):
            return False
    if key=="cc" and "còn thời hạn" in s and "mất giá trị" in s and "lập tức" in s and "không" not in s:
        return facts["auto_expiry"]
    if key=="cv" and "trong khi" in s:
        # A contradicted conjunct refutes the whole claim. A supported one
        # alone cannot establish the other conjunct.
        for clause in s.split("trong khi"):
            if interest(clause,facts) is False:
                return False
        return None
    if re.search(r"\b(?:nhưng|trong khi|đồng thời)\b",s):
        return None
    if key=="metro" and day>=date.fromisoformat(facts["opened"]):
        if re.fullmatch(r"(?:tuyến )?metro số 1 bến thành\s*[-–]\s*suối tiên đã (?:chính thức )?vận hành(?: thương mại)?(?: phục vụ người dân)?[.!]?",s):
            return True
    if key=="cv":
        return interest(s,facts)
    if key=="ld":
        return retirement(s,facts)
    if key=="gdp" and f"9 tháng đầu năm {facts['year']}" in s and "trên" in s:
        m = re.search(r"tăng trưởng[^%]*trên (\d+(?:[.,]\d+)?)%",s)
        if m and day>=date(facts["year"],11,1) and "không" not in s:
            return facts["growth_9m"] > float(m[1].replace(",","."))
    if key=="ls" and "hiện hành" in s and facts["start"]<=day.isoformat()<=facts["reviewed_through"]:
        m = re.search(r"(?:lên|là|bằng) (\d+[.,]\d+) triệu đồng/tháng",s)
        if m and "không" not in s:
            return round(float(m[1].replace(",","."))*1e6)==facts["amount"]
    if key=="them" and "cuối cấp" in s and "ôn thi tốt nghiệp" in s and "trường" in s:
        if "cấm" in s and "hoàn toàn" in s and "không" not in s:
            return not facts["voluntary"]
        if "cho phép" in s and "miễn phí" in s and "không" not in s and "bắt buộc" not in s and "học phí" not in s:
            return facts["fee"]==0
    if key=="thi" and "thí sinh" not in s:
        year = facts["year"]
        if day.year != year or day < date(year,*reversed(facts["answers"])) or re.search(rf"năm (?!{year})\d{{4}}",s):
            return None
        if "đáp án" in s and "công bố" in s and "không" not in s:
            m = re.search(r"ngày (\d{1,2})/(\d{1,2})\b",s)
            if m and "và chương trình" not in s:
                return list(map(int,m.groups())) == facts["answers"]
        if "năm nay" in s and "đình chỉ tổ chức" in s and "không" not in s:
            return not facts["held"]


def traffic_checks(claim,tier_of):
    """Check both sides of penalty ranges against independently selected clauses."""
    from .local_references import DECREE, lookup, passages
    if "168/2024" not in claim or re.search(r"tai nạn|ưu tiên|không bị|trừ điểm|cao tốc",claim):
        return None
    pieces = re.split(r",\s*(?:còn|đồng thời)\s+| và (?=lỗi )",claim)
    confiscation = "tịch thu" in claim and re.search(r"lần (?:vi phạm )?đầu",claim)
    if len(pieces)<2 and not confiscation:
        return None
    def amount(pair):
        return int(pair[0].replace(".","")) * (1000000 if pair[1] else 1)
    def bounds(text):
        m = re.findall(r"từ\s+([\d.]+)\s*(triệu)?\s*(?:đồng\s*)?đến\s+([\d.]+)\s*(triệu)?\s*đồng",text)
        if len(m)!=1:
            return None
        return amount(m[0][:2]),amount(m[0][2:])
    outcomes, cited = [], []
    for part in pieces:
        refs = lookup(part,tier_of)
        if len(refs)!=1 or refs[0].source_url!=DECREE or refs[0].tier!=1:
            return None
        ev = passages(part.replace("tịch thu",""),refs)
        if not ev or not bounds(part) or not bounds(ev[0].text.lower()):
            return None
        cited.append(ev[0].text)
        outcomes.append(bounds(part)==bounds(ev[0].text.lower()))
        if "tịch thu" in part:
            if not confiscation or "tái phạm" not in ev[0].text.lower() or "không" in part:
                return None
            outcomes.append(False)
    return all(outcomes),dict(url=DECREE,domain=urlsplit(DECREE).hostname,
                              text="\n".join(cited),origin="public_archive",tier=1)


def supplement(claim,domain,payload,now=None):
    """Only fill abstentions. Keep contextual links out of the evidence count."""
    if domain not in ("news","law") or payload["sources"] or payload["verdict"]!="INSUFFICIENT_EVIDENCE":
        return payload
    from configs.law_sources import tier_of_law
    from configs.news_sources import tier_of
    day = vn_time(now).date()
    text = " ".join(claim.casefold().split())
    refs = {item["url"]:item for item in payload.get("reference_links",[])}
    decision = traffic_checks(text,tier_of_law) if domain=="law" else None
    for key,row in records().items():
        if not re.search(row["pattern"],text):
            continue
        if key in ("fuel","f4") and (key=="f4") != bool(re.search(r"\b\d{1,2}/0?4\b",text)):
            continue
        url = row["url"]
        host = urlsplit(url).hostname
        tier = (tier_of_law if domain=="law" else tier_of)(host)
        if not tier:
            continue
        rec = dict(domain=host,url=url,text=row["text"],origin="reviewed_record",tier=tier,
                   snapshot_date=row["reviewed_on"])
        outcome = compare(key,text,row.get("facts",{}),day)
        if key in ("thi","gdp","ls","vacc") and day > date.fromisoformat(row["reviewed_on"]):
            outcome = None
        if outcome is None or tier!=1:
            refs[url] = rec
            continue
        if outcome and re.search(r",\s*(?:và|còn|nhưng|trong khi)|đồng thời",text) and not (
                key=="cv" and "và trường hợp" in text):
            refs[url] = rec
            continue
        decision = (outcome,rec)
        break
    if decision:
        outcome, rec = decision
        payload.update(sources=[rec],num_sources_checked=1,
                       verdict="CONFIRMED_TRUE" if outcome else "CONFIRMED_FALSE",
                       explanation="Đối chiếu dữ kiện đã chuẩn hóa. "+rec["text"],
                       confidence_percent=90,confidence_calibrated=False,conformal_guarantee=None,
                       pairwise_summary=None,decision_method="record_comparison")
        refs.pop(rec["url"],None)
        if rec["origin"]=="reviewed_record":
            # An editorial fact record must never appear as a verbatim quote.
            payload["minimum_edit_repair"] = None
            payload["vn_hierarchical_decomposition"] = None
            payload["sw_factscore_percent"] = None
            payload["compound_factuality_status"] = None
            payload["compound_factuality_status_vn"] = None
    payload["reference_links"] = list(refs.values())
    return payload
