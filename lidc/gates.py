"""Check config.LIDC['gates'] against results/lidc/data/gates_input.json. Exit 0 = all pass; exit 3 = a gate failed
(results/lidc/STOPPED.md written)."""
import json
import shutil
import sys

import config as C

L = C.LIDC
G = L["gates"]


def main():
    g = json.load(open(L["results"] / "data" / "gates_input.json"))
    free = shutil.disk_usage(__file__).free / 1e9
    checks = [
        ("a: labelled train nodules >= %d" % G["min_labelled_train"], g["labelled_train"] >= G["min_labelled_train"], g["labelled_train"]),
        ("a: malignant val nodules >= %d" % G["min_malignant_val"], g["malignant_val"] >= G["min_malignant_val"], g["malignant_val"]),
        ("b: concepts surviving grouping >= %d" % G["min_concepts_surviving"], g["n_concepts_surviving"] >= G["min_concepts_surviving"], g["concepts_surviving"]),
        ("c: free space on C: > %d GB" % G["min_free_gb_c"], free > G["min_free_gb_c"], round(free, 1)),
        ("d: no exact-duplicate crop in both train and val", g["train_val_exact_dup_groups"] == 0, g["train_val_exact_dup_groups"]),
    ]
    lines = [f"- [{'PASS' if ok else 'FAIL'}] {n}: {v}" for n, ok, v in checks]
    (L["results"] / "gates_result.md").write_text("# Gates\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    if not all(ok for _, ok, _ in checks):
        (L["results"] / "STOPPED.md").write_text("# STOPPED: gate failed\n\n" + "\n".join(lines) +
                                                 "\n\nState: download, cropping and data report finished; no model trained.\n")
        sys.exit(3)


if __name__ == "__main__":
    main()
