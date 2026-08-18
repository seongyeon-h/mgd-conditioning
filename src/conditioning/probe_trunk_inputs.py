#!/usr/bin/env python
"""Does changing the trunk's INPUTS put interface information into z?

The measurement that motivates this: for 41 of the 42 MGBench failures the frozen
distogram head reads essentially nothing off z (R-precision median 0.0000, against
0.9524 on the 39 successes). An adapter operating on z cannot invent what is not
there, which is why five experiments of adapter/loss/LoRA variations moved nothing
on those complexes. So the question moves upstream to what feeds the trunk:

    templates      a known structure, injected directly
    paired MSA     inter-chain co-evolution, which unpaired MSA cannot carry
    both

Nothing is trained and nothing is cached. One trunk forward per complex, the
frozen distogram head is read off the resulting z, and the inter-chain contact
recall is logged. That is the same quantity EXP-06 measured at Spearman 0.86
against DockQ, so it stands in for structure without paying 200 denoising steps.

No caching is deliberate: the shared volume was at 96% capacity, and a full-size
z is ~110 MB. We only need one scalar per complex, so writing z would cost 4 GB to
recover numbers we can compute in the same pass.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


class _TrunkDone(Exception):
    """Abort the forward once the last recycling pass has produced z."""


def build_yaml(row, msa_dir: Path, dst: Path, templates=None, paired_dir=None):
    """boltz YAML. `templates` is a list of CIF paths; `paired_dir` swaps in a
    paired a3m when one exists for this complex."""
    lines = ["version: 1", "sequences:"]
    lines_prot = []
    for e in row.get("sequences") or []:
        if "protein" in e:
            p = e["protein"]
            name = Path(p["msa"]).name
            msa = (msa_dir / name).resolve()
            if paired_dir is not None:
                # the server path writes <complex_id>_<chain_index>.csv, which
                # carries the pairing key column; our precomputed files are
                # content-addressed a3m, so match on position instead of name
                cand = paired_dir / f"{row['complex_id']}_{len(lines_prot)}.csv"
                if cand.exists():
                    msa = cand.resolve()
                else:
                    return False
            lines_prot.append(1)
            lines += [f"  - protein:",
                      f"      id: {p['id']}",
                      f"      sequence: {p['sequence']}",
                      f"      msa: {msa.as_posix()}"]
        elif "ligand" in e:
            lg = e["ligand"]
            lines += [f"  - ligand:", f"      id: {lg['id']}"]
            if lg.get("ccd"):
                lines.append(f"      ccd: {lg['ccd']}")
            else:
                lines.append(f"      smiles: '{lg['smiles']}'")
    if templates:
        lines.append("templates:")
        for t in templates:
            lines.append(f"  - cif: {Path(t).resolve().as_posix()}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def contact_recall(z, head_w, head_b, xyz, mask, chain, boundaries, topk_mult=1.0):
    """Frozen-head inter-chain contact recall, exactly as the project defines it.

    R-precision: take as many predicted contacts as there truly are, count how
    many are right. At that budget precision == recall, so it is comparable to
    `contact_recall_inter` used throughout.
    """
    a = np.where(mask & (chain == 0))[0]
    b = np.where(mask & (chain == 1))[0]
    if len(a) < 5 or len(b) < 5:
        return None, 0
    d = np.linalg.norm(xyz[a][:, None, :] - xyz[b][None, :, :], axis=-1)
    lab = (d < 8.0).ravel()
    k = int(lab.sum())
    if k == 0:
        return None, 0
    zz = torch.as_tensor(np.asarray(z[np.ix_(a, b)]), dtype=torch.float32)
    logits = zz @ head_w.T + head_b
    p = torch.softmax(logits, -1)[..., boundaries < 8.0].sum(-1).numpy().ravel()
    idx = np.argpartition(-p, k - 1)[:k]
    return float(lab[idx].sum() / k), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--role", default="mgbench88")
    ap.add_argument("--only", default="")
    ap.add_argument("--templates", type=Path, default=None,
                    help="templates.json from fetch_templates.py")
    ap.add_argument("--paired-msa-dir", type=Path, default=None)
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str((args.root / "scripts_cache").resolve()))
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule   # noqa
    from boltz.main import (BoltzProcessedInput, Boltz2DiffusionParams,
                            BoltzSteeringParams, MSAModuleArgs,
                            PairformerArgsV2, process_inputs)
    from boltz.model.models.boltz2 import Boltz2

    data = args.root / "data"
    msa_dir = args.msa_dir or (data / "msa")
    rows = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("role") == args.role]
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        rows = [r for r in rows if any(p in r["complex_id"] for p in pats)]
    rows = [r for r in rows if (r.get("n_tokens") or 0) <= args.max_tokens]
    tmpl = json.loads(args.templates.read_text(encoding="utf-8")) if args.templates else {}
    n_t = sum(1 for r in rows if tmpl.get(r["complex_id"], {}).get("templates"))
    print(f"[{args.tag}] complexes {len(rows)}   with templates {n_t}   "
          f"paired MSA dir {args.paired_msa_dir}")

    work = data / f"_probe_{args.tag}"
    (work / "yaml").mkdir(parents=True, exist_ok=True)
    keep = []
    for r in rows:
        ok = build_yaml(r, msa_dir, work / "yaml" / f"{r['complex_id']}.yaml",
                        templates=tmpl.get(r["complex_id"], {}).get("templates"),
                        paired_dir=args.paired_msa_dir)
        if ok:
            keep.append(r)
        else:
            print(f"  - {r['complex_id']}: no MSA in {args.paired_msa_dir}, skipped")
    rows = keep
    print(f"[{args.tag}] proceeding with {len(rows)} targets")
    out_dir = work / "processed"
    process_inputs(data=sorted((work / "yaml").glob("*.yaml")), out_dir=out_dir,
                   ccd_path=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "ccd.pkl",
                   mol_dir=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "mols",
                   use_msa_server=False, msa_server_url="",
                   msa_pairing_strategy="greedy", boltz2=True)
    processed = BoltzProcessedInput(
        manifest=__import__("boltz.data.types", fromlist=["Manifest"]).Manifest.load(
            out_dir / "processed" / "manifest.json"),
        targets_dir=out_dir / "processed" / "structures",
        msa_dir=out_dir / "processed" / "msa",
        constraints_dir=(out_dir / "processed" / "constraints"),
        template_dir=(out_dir / "processed" / "templates"),
        extra_mols_dir=(out_dir / "processed" / "mols"))
    dm = Boltz2InferenceDataModule(manifest=processed.manifest,
                                   target_dir=processed.targets_dir,
                                   msa_dir=processed.msa_dir,
                                   mol_dir=Path(os.environ.get("BOLTZ_CACHE", "checkpoints")) / "mols",
                                   num_workers=2, constraints_dir=processed.constraints_dir,
                                   template_dir=processed.template_dir,
                                   extra_mols_dir=processed.extra_mols_dir, override_method=None)

    model = Boltz2.load_from_checkpoint(
        args.ckpt, strict=True, map_location="cpu",
        predict_args={"recycling_steps": args.recycling, "sampling_steps": 1,
                      "diffusion_samples": 1, "max_parallel_samples": 1,
                      "write_confidence_summary": False, "write_full_pae": False,
                      "write_full_pde": False},
        diffusion_process_args=vars(Boltz2DiffusionParams()) if not hasattr(
            Boltz2DiffusionParams(), "__dataclass_fields__") else __import__(
            "dataclasses").asdict(Boltz2DiffusionParams()),
        ema=False, use_kernels=False,
        pairformer_args=__import__("dataclasses").asdict(PairformerArgsV2()),
        msa_args=__import__("dataclasses").asdict(MSAModuleArgs(use_paired_feature=True)),
        steering_args=__import__("dataclasses").asdict(BoltzSteeringParams()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    W = next(v.float() for k, v in sd.items()
             if k.endswith("distogram_module.distogram.weight"))
    B = next((v.float() for k, v in sd.items()
              if k.endswith("distogram_module.distogram.bias")), torch.zeros(W.shape[0]))
    boundaries = np.linspace(2.0, 22.0, W.shape[0])

    grab = {}
    n_pf = args.recycling + 1

    def on_pf(_m, _i, out):
        grab["calls"] = grab.get("calls", 0) + 1
        if grab["calls"] >= n_pf:
            grab["z"] = out[1].detach()
            raise _TrunkDone
    model.pairformer_module.register_forward_hook(on_pf)

    ids = [r.id for r in processed.manifest.records]
    meta = {r["complex_id"]: r for r in rows}
    res, t0 = [], time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, batch in enumerate(dm.predict_dataloader()):
            cid = ids[k] if k < len(ids) else f"idx{k}"
            grab.clear()
            batch = {kk: (v.to(dev) if torch.is_tensor(v) else v)
                     for kk, v in batch.items()}
            try:
                model(batch, recycling_steps=args.recycling,
                      num_sampling_steps=1, diffusion_samples=1)
            except _TrunkDone:
                pass
            except Exception as e:                             # noqa: BLE001
                print(f"  ! {cid}: {type(e).__name__}: {str(e)[:110]}", flush=True)
                continue
            if "z" not in grab:
                print(f"  ! {cid}: trunk output not captured", flush=True)
                continue
            z = grab["z"].squeeze(0).float().cpu().numpy()

            tp = args.target_dir / f"{cid}.npz"
            if not tp.exists():
                print(f"  ! {cid}: no GT target", flush=True)
                continue
            t = np.load(tp, allow_pickle=True)
            xyz, msk = t["token_xyz"], t["token_mask"]
            q = [e["protein"]["sequence"] for e in (meta[cid].get("sequences") or [])
                 if "protein" in e]
            n = z.shape[0]
            chain = np.full(n, 2, dtype=np.int64)
            if len(q) >= 2:
                chain[:len(q[0])] = 0
                chain[len(q[0]):len(q[0]) + len(q[1])] = 1
            m = min(n, len(msk))
            rec, npos = contact_recall(z[:m, :m], W, B, xyz[:m], msk[:m],
                                       chain[:m], boundaries)
            has_t = bool(tmpl.get(cid, {}).get("templates"))
            res.append(dict(complex_id=cid, tag=args.tag, recall=rec,
                            n_contacts=npos, n_tokens=int(n), templates=has_t))
            print(f"  {cid:<20} recall {('%.4f' % rec) if rec is not None else '  n/a'}"
                  f"  contacts {npos:5d}  tokens {n:5d}  tmpl {int(has_t)}"
                  f"  [{len(res)}/{len(rows)}  {(time.time()-t0)/max(len(res),1):.1f}s each]",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    got = [r["recall"] for r in res if r["recall"] is not None]
    print(f"\n[{args.tag}] scored {len(got)}   recall median "
          f"{np.median(got) if got else float('nan'):.4f}   -> {args.out}")


if __name__ == "__main__":
    main()
