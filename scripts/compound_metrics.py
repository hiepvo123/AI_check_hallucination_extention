"""Score edits at original character offsets and audit salience-weighted predictions."""
import re
from statistics import mean


def localization(case, edits):
    text, gold = case["claim"], case["target_wrong_span"]
    if not gold or text.count(gold) != 1:
        raise ValueError(f"Missing or ambiguous gold span: {case['id']}")
    start = text.index(gold)
    target = (start, start + len(gold))
    spans = []
    for edit in edits:
        left, right = edit["start"], edit["end"]
        if not 0 <= left < right <= len(text):
            raise ValueError("Invalid edit offsets")
        spans.append((left, right))
    tokens = list(re.finditer(r"\w+|[^\w\s]", text))

    def positions(intervals):
        return {i for i, t in enumerate(tokens)
                if any(t.start() < b and t.end() > a for a, b in intervals)}

    expected, predicted = positions([target]), positions(spans)
    hits = len(expected & predicted)
    return dict(gold=target, predicted=spans, exact=spans == [target],
                precision=hits / max(len(predicted), 1), recall=hits / len(expected),
                f1=2 * hits / (len(expected) + len(predicted)),
                iou=hits / len(expected | predicted))


def audit(cases, outputs):
    rows, groups, spans = [], {}, []
    for case in cases:
        out = outputs[case["id"]]
        dec = out.get("decomp") or {}
        props = dec.get("propositions", [])
        weight = sum(p["salience_weight"] for p in props)
        supported = sum(p["salience_weight"] for p in props if p["proposition_verdict"] == "TRUE")
        score = round(100 * (supported / weight), 1) if weight else None
        group = groups.setdefault(case["compound_type"], [])
        if score is not None:
            group.append(score)
        row = dict(id=case["id"], category=case["compound_type"], verdict=out["verdict"],
                   sw=score, reported=dec.get("sw_factscore_percent"),
                   propositions=[[p["proposition_text"], p["proposition_verdict"], p["salience_weight"]] for p in props])
        if case.get("target_wrong_span"):
            edits = (dec.get("minimum_edit_repair") or {}).get("edits_applied", [])
            row["location"] = localization(case, edits)
            spans.append(row["location"])
        rows.append(row)
    return dict(span_repair_eligible=len(spans),
                span_repair_localized_count=sum(x["exact"] for x in spans),
                span_repair_localization_rate_pct=round(100*mean(int(x["exact"]) for x in spans), 2) if spans else None,
                macro_token_pct={k: round(100*mean(x[k] for x in spans), 2) if spans else None
                                 for k in ("precision","recall","f1","iou")},
                mean_sw_factscore_by_type={k: round(mean(v), 2) if v else None for k,v in groups.items()},
                sw_missing=sum(r["sw"] is None for r in rows),
                sw_mismatches=[r["id"] for r in rows if r["reported"] != r["sw"]],
                audit_rows=rows)
