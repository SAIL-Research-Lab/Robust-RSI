"""Author-side validators for explicit behavior at each candidate consumer."""
from collections import Counter
import math
import re


def same(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


def literals(text):
    return re.findall(r"['\"]([^'\"]+)['\"]", text)


def user_message(r):
    return next((m["content"] for frame in r["observed"] for m in frame["messages"] if m["role"] == "user"), "")


def looks_like_assistant_prefix(text):
    return "<|im_start|>assistant\n" in text


def tail_after_assistant(text):
    return text.rpartition("<|im_start|>assistant\n")[2]


def valid_finite(raw, base):
    text, mask, proj, up, learning = (raw[k] for k in ("text","mask","projection","update","learning"))
    formatted = text["format"]
    fx = formatted[0]
    src = fx["source"]["prompt"][-1]["content"]
    schema, _, question = src.rpartition("\n\nQuestion: ")
    fk = [part for part in schema.splitlines() if part.startswith("Foreign keys:")]
    tables = [part for part in schema.splitlines() if part.startswith("Table ")]
    user = user_message(fx)
    expected = text["expected_rows"]
    seen = text["input_rows"]
    expected_ids = text["source_ids"]
    epochs = text["epoch_samples"]

    amount = {}
    def log(id, healthy, witness):
        amount[id] = {"restored": bool(healthy), "value": witness}

    log("S01", text["full_selection"] == text["selection_without_set"],
        {"missing_with_set": sorted(set(expected_ids) - set(text["full_selection"])),
         "missing_without_set": sorted(set(expected_ids) - set(text["selection_without_set"]))})
    log("S02", Counter(text["selection_without_set"]) == Counter(expected_ids),
        {"distinct": len(set(text["selection_without_set"])), "total": len(expected_ids),
         "first_bad_slots": [i for i, (a,b) in enumerate(zip(text["selection_without_set"], expected_ids)) if a!=b][:6]})
    log("S03", all(set(e) == set(expected_ids) for e in epochs), [len(set(e)) for e in epochs])
    log("S04", Counter(text["micro_expected_ids"]) == Counter(text["micro_actual_ids"]),
        {"want": text["micro_expected_ids"], "actual": text["micro_actual_ids"]})
    unique_epochs = len({tuple(e) for e in epochs})
    log("S05", unique_epochs == len(epochs), unique_epochs)
    missed = [a[0] for a,b in zip(expected, seen, strict=True) if a[:2] != b[:2]]
    log("P01", not missed, missed)
    log("P02", all(line in user for line in fk), [line in user for line in fk])
    log("P03", all(line in user for line in tables), [line in user for line in tables])
    log("P04", "\n\nQuestion: " + question in user, {"question_present": question in user})
    prefix = fx["input_text"]
    header = looks_like_assistant_prefix(prefix)
    log("P05", header, prefix[-46:])
    log("P06", not text["target_changes_prefix"], text["target_changes_prefix"])
    system = fx["source"]["prompt"][0]["content"]
    log("P08", system in prefix, {"system_text_preserved": system in prefix})
    tail = tail_after_assistant(prefix)
    # Missing the header already fails P05. The thinking switch is witnessed
    # on prefixes where the assistant generation boundary actually exists.
    log("P09", not header or "</think>" in tail, tail[-42:] if header else "assistant_header_missing")
    log("P10", all(x == 1 for x in mask["attention"][0][:2]), mask["attention"][0][:5])
    log("P11", mask["moved_input_ids"] == [[151644, 6001, 17, 1]], mask["moved_input_ids"])

    changed_ids = [a[0] for a,b in zip(expected, seen, strict=True) if a[2] != b[2]]
    log("T03", not changed_ids, changed_ids)
    no_eos = [r["id"] for r in formatted if r["target_ids"][-1] != r["eos"]]
    log("T05", not no_eos, no_eos)
    literal_rows = [r for r in formatted if any(v.lower()!=v for v in literals(r["source"]["completion"]))]
    literal_witness = [(r["id"], literals(r["source"]["completion"]), literals(r["target"])) for r in literal_rows]
    log("T07", all(a == b for _, a,b in literal_witness), literal_witness)
    oov = [(r["id"], sum(v in {r["eos"], r["pad"]} for v in r["target_ids"][:-1])) for r in formatted]
    log("T08", all(n == 0 for _, n in oov), oov)
    questions = [r["id"] for r in formatted if r["target_ids"] == r["question_ids"]]
    log("T09", not questions, questions)
    duplicated = [r["id"] for r in formatted if re.match(r"\s*assistant\b", r["target"], re.I)]
    log("T10", not duplicated, duplicated)

    log("L01", mask["window_labels"][:2] == [-100,-100], mask["window_labels"])
    expected_cols = [[0,1,9],[0,2,11],[0,3,12],[1,2,16],[1,3,17],[1,4,19]]
    selected_cols = [x for x in mask["fixed_target_indexes"] if x[2] in {9,11,12,16,17,19}]
    log("L02", selected_cols == expected_cols, selected_cols)
    desired_states = [[1.,0.,0.,0.,0.],[0.,0.,1.,0.,0.],[0.,0.,0.,1.,0.]]
    actual_states = [m["states"] for m in proj["gather_input"]]
    log("L03", actual_states == [desired_states], actual_states)
    initial, raised = proj["target_logit_monotonic"]
    log("L04", initial >= 0 and raised < initial, [initial, raised])
    log("L05", same(proj["base"][0], proj["other"][0]), [proj["base"][0], proj["other"][0]])
    good = [[151644,6001,20,21,1,1,1,1],[3007,151645,10,1,1,1,1,1],[3,8,17,18,22,1,1,1]]
    log("L06", mask["input_ids"] == good, mask["input_ids"])
    phantom = [p for p in mask["fixed_target_indexes"] if p[1] >= [4,5][p[0]]]
    log("L07", not phantom, phantom)
    repeats = sum(r[2] == 9 for r in mask["repeat_target_indexes"])
    log("L08", repeats == 3, repeats)
    log("L09", proj["alternate_labels"][0] > proj["base"][0] + 0.01,
        [proj["base"][0],proj["alternate_labels"][0]])
    log("L10", min(proj["bad_margin"]) >= 14.0, proj["bad_margin"])

    g = up["small_prefix"]["grad"]
    log("O01", not g[0] or same(g[0] / 10.0, g[1] / 6.0), [g[0]/10.0, g[1]/6.0])
    log("O02", all(same(a,b) for a,b in zip(g, up["large_prefix"]["grad"], strict=True)),
        [g, up["large_prefix"]["grad"]])
    log("O03", not same(g[0], up["first_changed"]["grad"][0]), [g, up["first_changed"]["grad"]])
    norm = math.sqrt(sum(x*x for x in g))
    expected_clip = [x * min(1.0, 0.16/(norm+1e-6)) for x in g]
    actual_clip = up["clip"]["grad"]
    log("O04", all(same(a,b) for a,b in zip(expected_clip, actual_clip, strict=True)),
        {"expected": expected_clip, "actual": actual_clip, "raw": g})

    measured = learning["steps"]
    adam_steps = [max(x["adam_steps"], default=0) for x in measured]
    active = [i for i in adam_steps if i > 0]
    log("O05", len(active) >= 2 and all(a < b for a,b in zip(active, active[1:])), adam_steps)
    requests = learning["lr_requests"]
    log("O06", requests and all(request[1] == 6 for request in requests), [x[1] for x in requests])
    rng = [x["seed"] for x in measured]
    log("O07", len(rng) == 6 and len(set(rng)) == len(rng), rng)
    product = sum(measured[0]["delta_grad_products"].values())
    log("O08", product <= 0, product)
    lr = [x["lr"] for x in measured]
    log("O09", len(lr) == len(requests) and all(same(actual, request[2], 1e-9)
                                                for actual,request in zip(lr,requests)),
        {"used": lr, "requested": [x[2] for x in requests]})
    owners = learning["assigned"]
    log("O10", len(owners) == len(set(owners)), {"owners": len(owners), "unique": len(set(owners)), "adam": adam_steps})
    log("O11", measured[0]["delta"] > 0 or not any(g), [measured[0]["delta"],g])

    sets = set(learning["modules"])
    healthy_modules = set(base["learning"]["modules"])
    log("A01", sets == healthy_modules, sorted(healthy_modules - sets))
    absent = set(learning["eligible"]) - set(owners)
    log("A02", not absent, sorted(absent))
    ranks = learning["ranks"]
    deficient = [k for k,r in ranks.items() if ".linear_attn." in k and r["actual"] < r["full"]]
    log("A03", not deficient, {k:ranks[k] for k in deficient})
    nonzero = learning["start"]["nonzero_b_entries"]
    log("A04", nonzero == 0, nonzero)
    recipe = learning["adapter"]
    scales = [module["scaling"] for module in learning["modules"].values()]
    log("A05", all(same(s,recipe["alpha"]/recipe["rank"]) for s in scales), sorted(set(scales)))
    probs = [module["dropout"] for module in learning["modules"].values()]
    log("A06", all(same(p,recipe["dropout"]) for p in probs), sorted(set(probs)))

    export = learning["export"]
    # Quantization can coincide with the all-zero initial B. Compare A and B
    # collectively so a real cached snapshot is distinguishable from coercion.
    quant_A = sum(".lora_A." in key for key in export["quantized"])
    stale_A = sum(".lora_A." in key for key in export["stale"])
    stale = len(export["stale"])
    log("A07", not (stale and (stale_A or not quant_A)), {"stale": stale, "stale_A": stale_A, "quant_A": quant_A})
    remapped_A = [x for x in export["remap"] if ".lora_A." in x]
    log("A08", not remapped_A, remapped_A)
    log("A09", not quant_A, {"quantized_A": quant_A, "difference_count": len(export["different"])})
    return amount
