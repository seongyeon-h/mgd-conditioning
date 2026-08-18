#!/usr/bin/env python
"""Audit the manifest tags the dataloader keys on.

Every selection the loader makes is a string comparison against a field in the
manifest — `cache_group`, `role`, `lig_class`, `unseen`. A typo or a missing
field does not raise; it silently drops rows or, worse, lets a held-out row into
training. This checks the fields exist, take only known values, and are mutually
consistent, and that no row appears in two manifests under different tags.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = {"selected", "unseen_x", "eval", "mgd_core", "sweep_existing"}
ROLES = {"train", "train_mgtbind", "train_newpdb", "dev", "mgbench88",
         "holdout_seq_overlap"}
CLASSES = {"glue_like", "cofactor", "lipid", "fragment", "pigment", None}
REQUIRED = ("complex_id", "pdb_id", "sequences", "n_tokens", "structure_path")


def load(p):
    return [json.loads(l) for l in Path(p).open(encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    args = ap.parse_args()

    seen = defaultdict(dict)      # complex_id -> manifest -> (group, role)
    problems = []

    for m in args.manifests:
        rows = load(m)
        name = Path(m).name
        g = Counter(r.get("cache_group", "selected") for r in rows)
        ro = Counter(r.get("role") for r in rows)
        lc = Counter(r.get("lig_class") for r in rows)
        print(f"\n=== {name}  ({len(rows)} rows) ===")
        print(f"  cache_group  {dict(g)}")
        print(f"  role         {dict(ro)}")
        print(f"  lig_class    {dict(lc)}")

        ids = Counter(r["complex_id"] for r in rows)
        dup = {k: v for k, v in ids.items() if v > 1}
        if dup:
            problems.append(f"{name}: {len(dup)} duplicate complex_id "
                            f"(e.g. {list(dup)[:3]})")

        for r in rows:
            for f in REQUIRED:
                if f not in r:
                    problems.append(f"{name}/{r.get('complex_id','?')}: "
                                    f"missing `{f}`")
                    break
            grp = r.get("cache_group", "selected")
            if grp not in GROUPS:
                problems.append(f"{name}/{r['complex_id']}: unknown "
                                f"cache_group `{grp}`")
            if r.get("role") not in ROLES:
                problems.append(f"{name}/{r['complex_id']}: unknown role "
                                f"`{r.get('role')}`")
            if r.get("lig_class") not in CLASSES:
                problems.append(f"{name}/{r['complex_id']}: unknown lig_class "
                                f"`{r.get('lig_class')}`")
            # cross-field consistency: an eval row must be dev or mgbench88,
            # and a training row must never be
            if grp == "eval" and r.get("role") not in ("dev", "mgbench88"):
                problems.append(f"{name}/{r['complex_id']}: cache_group=eval "
                                f"but role={r.get('role')}")
            if grp != "eval" and r.get("role") in ("dev", "mgbench88"):
                problems.append(f"{name}/{r['complex_id']}: role="
                                f"{r['role']} but cache_group={grp}")
            if r.get("role") == "train_newpdb" and not r.get("unseen"):
                problems.append(f"{name}/{r['complex_id']}: post-cutoff row "
                                f"not tagged unseen")
            nprot = sum(1 for e in r["sequences"] if "protein" in e)
            nlig = sum(1 for e in r["sequences"] if "ligand" in e)
            if nprot != 2 or nlig != 1:
                problems.append(f"{name}/{r['complex_id']}: {nprot} proteins "
                                f"/ {nlig} ligands, expected 2/1")
            seen[r["complex_id"]][name] = (grp, r.get("role"))

    # `cache_group` is a per-manifest view and IS re-tagged on purpose — the
    # sweep set relabels `selected` rows as `sweep_existing`. `role` is the
    # row's identity and must never differ, because that is how a held-out row
    # would silently become a training row.
    for cid, per in seen.items():
        roles = {v[1] for v in per.values()}
        if len(roles) > 1:
            problems.append(f"{cid}: role differs across manifests {per}")
        groups = {v[0] for v in per.values()}
        if ("eval" in groups) != (groups == {"eval"}):
            problems.append(f"{cid}: appears as eval in one manifest and "
                            f"non-eval in another {per}")

    print("\n" + "=" * 60)
    if problems:
        print(f"PROBLEMS: {len(problems)}")
        for p in problems[:40]:
            print("  !", p)
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more")
    else:
        print("all tags valid and consistent across manifests")


if __name__ == "__main__":
    main()
