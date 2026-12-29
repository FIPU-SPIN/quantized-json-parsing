"""Metrics per tier. Parsing and matching rules come verbatim from the noisy-parsing paper (scoring.py)."""
import math
from scoring import extract_json, matches_ground_truth, normalize_text

TIERS = {"tier_0": "tier_0_clean", "tier_1": "tier_1_lexical", "tier_2": "tier_2_conversational", "tier_3": "tier_3_cognitive"}


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 2), round(100 * (c + h), 2)


def judge(text, truth, command, distractor=None):
    """One output -> flags. Invalid output counts as wrong in every field."""
    try:
        p = extract_json(text)
    except ValueError:
        return dict(valid=False, exact=False, action=False, product=False, quantity=False, distractor=False, copied=False)
    prod, gold = normalize_text(p["product"]), normalize_text(truth["product"])
    return dict(valid=True, exact=matches_ground_truth(p, truth),
                action=normalize_text(p["action"]) == normalize_text(truth["action"]),
                product=prod == gold, quantity=p["quantity"] == truth["quantity"],
                distractor=distractor is not None and p["quantity"] == distractor and p["quantity"] != truth["quantity"],
                copied=prod != gold and prod in normalize_text(command))


def summarize(rows):
    out = {}
    for t in [*TIERS, "all"]:
        r = [x for x in rows if t in (x["tier"], "all")]
        if not r:
            continue
        n, s = len(r), {k: sum(x["flags"][k] for x in r) for k in r[0]["flags"]}
        out[t] = dict(n=n, emr=round(100 * s["exact"] / n, 2), emr_ci95=wilson(s["exact"], n),
                      schema_valid=round(100 * s["valid"] / n, 2), action=round(100 * s["action"] / n, 2),
                      product=round(100 * s["product"] / n, 2), quantity=round(100 * s["quantity"] / n, 2),
                      valid_but_wrong=round(100 * (s["valid"] - s["exact"]) / n, 2),
                      distractor_quantity=round(100 * s["distractor"] / n, 2), copied_wrong_product=round(100 * s["copied"] / n, 2))
    return out
