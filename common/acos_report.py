"""acos_report.py — metriche ACOS comuni a tutte le pipeline (GLiNER2.5 + Decide, ModernBERT, ...).

Formato d'ingresso (stesso per gold e predizioni, liste allineate frase per frase):
    {"id": ..., "text": "...", "quadruples": [{"aspect": str|None, "opinion": str|None,
                                                "category": "ENTITA#ATTRIBUTO", "sentiment": "positive"|...}]}
None = elemento implicito. Il confronto e' exact match sulle STRINGHE (protocollo primario della letteratura),
con insiemi per frase (le quadruple duplicate contano una volta sola).

Metriche (richieste del relatore):
  1. micro P/R/F1 di AO, ACO (senza sentiment), AOS (senza categoria), ACOS
  2. categoria divisa in entita' e attributo: micro-F1 di (A, entita', O) e (A, attributo, O),
     scomposizione degli errori di categoria sulle coppie con AO giusto, F1 macro sulle categorie
  3. breakdown nei 4 casi EA&EO / IA&EO / EA&IO / IA&IO (per AO e per ACOS)
  4. (solo in cascata) numero di quadruple per frase: MAE, % numero esatto, P/R/F1 per numero di
     quadruple annotate (1, 2, 3+), tabella annotate x predette
"""
from collections import defaultdict

TYPES = ["EA & EO", "IA & EO", "EA & IO", "IA & IO"]
CARD_LABELS = ["0", "1", "2", "3+"]


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": int(tp), "n_pred": int(n_pred), "n_gold": int(n_gold)}


def split_category(c):
    e, _, a = str(c).partition("#")
    return e, a


def quad_set(rec):
    return {(q["aspect"], q["category"], q["opinion"], q["sentiment"]) for q in rec["quadruples"]}


def _proj(quads, kind):
    if kind == "AO":
        return {(a, o) for a, c, o, s in quads}
    if kind == "ACO":
        return {(a, c, o) for a, c, o, s in quads}
    if kind == "AOS":
        return {(a, o, s) for a, c, o, s in quads}
    if kind == "ACOS":
        return set(quads)
    if kind == "A-ENT-O":
        return {(a, split_category(c)[0], o) for a, c, o, s in quads}
    if kind == "A-ATTR-O":
        return {(a, split_category(c)[1], o) for a, c, o, s in quads}
    raise ValueError(kind)


def micro(gold_q, pred_q, kind):
    tp = n_p = n_g = 0
    for g, p in zip(gold_q, pred_q):
        G, P = _proj(g, kind), _proj(p, kind)
        tp += len(G & P); n_p += len(P); n_g += len(G)
    return _prf(tp, n_p, n_g)


def quad_type(a, o):
    return f"{'IA' if a is None else 'EA'} & {'IO' if o is None else 'EO'}"


def _type_of(x, kind):
    if kind == "AO":
        return quad_type(x[0], x[1])
    if kind == "AOS":
        return quad_type(x[0], x[1])
    return quad_type(x[0], x[2])           # ACO, ACOS, A-ENT-O, A-ATTR-O: (a, c, o, ...)


def breakdown(gold_q, pred_q, kind):
    cnt = {t: [0, 0, 0] for t in TYPES}
    for g, p in zip(gold_q, pred_q):
        G, P = _proj(g, kind), _proj(p, kind)
        for x in P:
            cnt[_type_of(x, kind)][1] += 1
        for x in G:
            cnt[_type_of(x, kind)][2] += 1
        for x in G & P:
            cnt[_type_of(x, kind)][0] += 1
    return {t: _prf(*v) for t, v in cnt.items()}


def category_errors_on_correct_pairs(gold_q, pred_q):
    """Per ogni quadrupla predetta con coppia (A, O) presente nel gold: la categoria e' giusta,
    o solo l'entita', o solo l'attributo, o nessuno dei due? Stessa cosa per il sentiment."""
    out = {"n_pairs_ao_correct": 0, "category_exact": 0, "entity_ok_attribute_wrong": 0,
           "attribute_ok_entity_wrong": 0, "both_wrong": 0, "sentiment_ok": 0}
    for g, p in zip(gold_q, pred_q):
        gold_by_pair = defaultdict(lambda: {"cats": set(), "sents": set()})
        for a, c, o, s in g:
            gold_by_pair[(a, o)]["cats"].add(c)
            gold_by_pair[(a, o)]["sents"].add(s)
        for a, c, o, s in p:
            if (a, o) not in gold_by_pair:
                continue
            gb = gold_by_pair[(a, o)]
            out["n_pairs_ao_correct"] += 1
            e, at = split_category(c)
            g_ent = {split_category(x)[0] for x in gb["cats"]}
            g_att = {split_category(x)[1] for x in gb["cats"]}
            if c in gb["cats"]:
                out["category_exact"] += 1
            elif e in g_ent:
                out["entity_ok_attribute_wrong"] += 1
            elif at in g_att:
                out["attribute_ok_entity_wrong"] += 1
            else:
                out["both_wrong"] += 1
            out["sentiment_ok"] += int(s in gb["sents"])
    n = out["n_pairs_ao_correct"]
    out["rates"] = {k: (out[k] / n if n else 0.0) for k in
                    ("category_exact", "entity_ok_attribute_wrong", "attribute_ok_entity_wrong", "both_wrong", "sentiment_ok")}
    out["entity_accuracy"] = (out["category_exact"] + out["entity_ok_attribute_wrong"]) / n if n else 0.0
    out["attribute_accuracy"] = (out["category_exact"] + out["attribute_ok_entity_wrong"]) / n if n else 0.0
    return out


def macro_f1_categories(gold_q, pred_q):
    """F1 per categoria sulle triple ACO, poi media semplice sulle categorie presenti nel gold o nelle predizioni."""
    cnt = defaultdict(lambda: [0, 0, 0])
    for g, p in zip(gold_q, pred_q):
        G, P = _proj(g, "ACO"), _proj(p, "ACO")
        for x in P:
            cnt[x[1]][1] += 1
        for x in G:
            cnt[x[1]][2] += 1
        for x in G & P:
            cnt[x[1]][0] += 1
    per = {c: _prf(*v) for c, v in sorted(cnt.items())}
    in_gold = [c for c, v in per.items() if v["n_gold"] > 0]
    return {"macro_f1_all": sum(v["f1"] for v in per.values()) / len(per) if per else 0.0,
            "macro_f1_gold_categories": sum(per[c]["f1"] for c in in_gold) / len(in_gold) if in_gold else 0.0,
            "n_categories": len(per), "per_category": per}


def _bucket(n):
    return str(n) if n < 3 else "3+"


def cardinality(gold_q, pred_q):
    g_n = [len(g) for g in gold_q]
    p_n = [len(p) for p in pred_q]
    mae = sum(abs(a - b) for a, b in zip(g_n, p_n)) / len(g_n) if g_n else 0.0
    exact = sum(a == b for a, b in zip(g_n, p_n)) / len(g_n) if g_n else 0.0
    by_bucket = defaultdict(lambda: [0, 0, 0, 0])   # tp, n_pred, n_gold, n_sentences
    table = {r: {c: 0 for c in CARD_LABELS} for r in CARD_LABELS}
    for g, p in zip(gold_q, pred_q):
        b = _bucket(len(g))
        by_bucket[b][0] += len(g & p); by_bucket[b][1] += len(p); by_bucket[b][2] += len(g); by_bucket[b][3] += 1
        table[b][_bucket(len(p))] += 1
    per = {}
    for b in CARD_LABELS:
        if b in by_bucket:
            tp, n_p, n_g, n_s = by_bucket[b]
            per[b] = {**_prf(tp, n_p, n_g), "n_sentences": n_s}
    return {"mae": mae, "exact_rate": exact, "mean_gold": sum(g_n) / len(g_n) if g_n else 0.0,
            "mean_pred": sum(p_n) / len(p_n) if p_n else 0.0, "prf_by_gold_count": per,
            "table_gold_rows_x_pred_cols": table, "labels": CARD_LABELS}


def full_report(gold_records, pred_records, with_cardinality=True):
    assert len(gold_records) == len(pred_records), (len(gold_records), len(pred_records))
    for g, p in zip(gold_records, pred_records):
        assert g["text"] == p["text"], "frasi non allineate"
    gold_q = [quad_set(r) for r in gold_records]
    pred_q = [quad_set(r) for r in pred_records]
    rep = {k: micro(gold_q, pred_q, k) for k in ("AO", "ACO", "AOS", "ACOS", "A-ENT-O", "A-ATTR-O")}
    rep["breakdown_AO"] = breakdown(gold_q, pred_q, "AO")
    rep["breakdown_ACOS"] = breakdown(gold_q, pred_q, "ACOS")
    rep["category_errors_on_correct_pairs"] = category_errors_on_correct_pairs(gold_q, pred_q)
    rep["macro_categories"] = macro_f1_categories(gold_q, pred_q)
    if with_cardinality:
        rep["cardinality"] = cardinality(gold_q, pred_q)
    return rep


def print_report(rep, title=""):
    line = "=" * 72
    print(line); print(title); print(line)
    print(f"{'livello':<12}{'P':>9}{'R':>9}{'F1':>9}{'tp':>7}{'pred':>7}{'gold':>7}")
    for k in ("AO", "ACO", "AOS", "ACOS", "A-ENT-O", "A-ATTR-O"):
        m = rep[k]
        print(f"{k:<12}{m['precision']:>9.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}{m['tp']:>7}{m['n_pred']:>7}{m['n_gold']:>7}")
    print(f"\nDecadimento: AO {rep['AO']['f1']:.4f} -> ACO {rep['ACO']['f1']:.4f} ({rep['ACO']['f1'] - rep['AO']['f1']:+.4f})"
          f" | AO -> AOS {rep['AOS']['f1']:.4f} ({rep['AOS']['f1'] - rep['AO']['f1']:+.4f})"
          f" | ACOS {rep['ACOS']['f1']:.4f} ({rep['ACOS']['f1'] - rep['AO']['f1']:+.4f})")
    ce = rep["category_errors_on_correct_pairs"]
    print(f"\nSulle {ce['n_pairs_ao_correct']} coppie con AO giusto: categoria esatta {ce['rates']['category_exact']:.3f} | "
          f"entita' ok/attributo no {ce['rates']['entity_ok_attribute_wrong']:.3f} | attributo ok/entita' no "
          f"{ce['rates']['attribute_ok_entity_wrong']:.3f} | tutto sbagliato {ce['rates']['both_wrong']:.3f} | "
          f"sentiment ok {ce['rates']['sentiment_ok']:.3f}")
    print(f"accuratezza entita' {ce['entity_accuracy']:.3f} | accuratezza attributo {ce['attribute_accuracy']:.3f}")
    mc = rep["macro_categories"]
    print(f"F1 macro categorie (ACO): {mc['macro_f1_gold_categories']:.4f} su {sum(1 for v in mc['per_category'].values() if v['n_gold'])} categorie del gold")
    print(f"\n{'tipo':<10}{'AO F1':>9}{'ACOS P':>9}{'ACOS R':>9}{'ACOS F1':>9}{'gold':>7}")
    for t in TYPES:
        a, q = rep["breakdown_AO"][t], rep["breakdown_ACOS"][t]
        print(f"{t:<10}{a['f1']:>9.4f}{q['precision']:>9.4f}{q['recall']:>9.4f}{q['f1']:>9.4f}{q['n_gold']:>7}")
    if "cardinality" in rep:
        c = rep["cardinality"]
        print(f"\nNumero di quadruple: MAE {c['mae']:.3f} | % frasi con numero esatto {100 * c['exact_rate']:.1f} | "
              f"media gold {c['mean_gold']:.2f} | media pred {c['mean_pred']:.2f}")
        print(f"{'gold n':<8}{'frasi':>7}{'P':>9}{'R':>9}{'F1':>9}")
        for b, v in c["prf_by_gold_count"].items():
            print(f"{b:<8}{v['n_sentences']:>7}{v['precision']:>9.4f}{v['recall']:>9.4f}{v['f1']:>9.4f}")
        print("tabella annotate (righe) x predette (colonne):", c["labels"])
        for r in c["labels"]:
            print(f"  gold={r:<3}", [c["table_gold_rows_x_pred_cols"][r][k] for k in c["labels"]])
