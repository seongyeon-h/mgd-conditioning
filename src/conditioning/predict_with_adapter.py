#!/usr/bin/env python
"""Run `boltz predict` end-to-end with our trained Module-1 adapter (+LoRA)
spliced between the frozen trunk and the frozen denoiser.

WHY THIS EXISTS
The adapter has only ever been evaluated on the CACHED z, and that cache was
computed template-free. Templates are the largest single gain we have measured
(z contact recall 0.000 -> 0.780 on the 20 8BU* complexes; frozen PPI 44.3 ->
50.0) and they act on the INTERFACE axis, whereas LoRA's measured gain is on the
LIGAND axis (MG 30.0 -> 36.2). Whether the two compose cannot be answered off a
template-free cache: the adapter has to see template-informed z, which means
running the trunk live. Nothing is written to the cache, so the project's
no-re-caching rule is respected.

WHERE THE ADAPTER GOES
`Boltz2.forward` runs the trunk inside a recycling loop (boltz2.py:438-489) and
then hands the SAME (s, z) to both `distogram_module` and `structure_module`
(boltz2.py:491+). So one splice covers the distogram head and the denoiser at
once, exactly as in training.

⚠️ It must fire ONLY on the last recycling iteration. Training applied the
adapter once, to the final post-recycling z that the cache stores; applying it
every iteration would feed adapted z back into the next recycle, a regime that
never existed during training. This is enforced by counting pairformer calls
within one `Boltz2.forward` and acting when the count reaches `recycling_steps`.

⚠️ The adapter contains its own PairformerModule, so the wrapper is installed on
the model INSTANCE (`self.pairformer_module`), never on the class -- patching the
class would recurse into the adapter's own blocks.

USAGE
    python predict_with_adapter.py --adapter-ckpt runs/X/version_0/ckpt/step453.ckpt \
        --lora-rank 8 -- <all normal boltz predict args>

    # verify the splice reproduces the cached-z pipeline before trusting it
    python predict_with_adapter.py --adapter-ckpt ... --selfcheck -- <args>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts_train"))

_MGD: dict = {
    "target": None,      # index of the final pairformer call in this forward
    "n": 0,              # calls seen so far in this forward
    "installed": False,
    "adapter": None,
    "applied": 0,
    "dz": [],            # mean |delta z| per application, for the self-check
    "ds": [],
}


def _build(model, args):
    """Attach the adapter and LoRA to a live Boltz2 instance, once."""
    import torch
    from mgd_module1 import GatedPairformerAdapter, inject_lora

    dev = next(model.parameters()).device
    sd = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
    hp = sd.get("hyper_parameters") or {}
    sd = sd.get("state_dict", sd)

    # checkpoint hyper-parameters win over the CLI so a run can never be scored
    # under a configuration it was not trained in
    blocks = int(hp.get("blocks", args.blocks))
    gate = str(hp.get("gate", args.gate))
    lora = bool(hp.get("lora", args.lora_rank > 0))
    rank = int(hp.get("lora_rank", args.lora_rank))
    alpha = float(hp.get("lora_alpha", args.lora_alpha))
    sigma_cond = bool(hp.get("lora_sigma_cond", args.lora_sigma_cond))

    ad = {k[len("adapter."):]: v for k, v in sd.items() if k.startswith("adapter.")}
    if not ad:
        raise SystemExit("no adapter.* tensors in %s" % args.adapter_ckpt)
    adapter = GatedPairformerAdapter(blocks=blocks, gate=gate)
    missing, unexpected = adapter.load_state_dict(ad, strict=False)
    if missing or unexpected:
        raise SystemExit("adapter state_dict mismatch: missing=%s unexpected=%s"
                         % (list(missing)[:4], list(unexpected)[:4]))
    adapter = adapter.to(dev).eval()
    for p in adapter.parameters():
        p.requires_grad_(False)
    g = adapter.gate_stats()
    print("[mgd] adapter: %d block(s), gate=%s, g_z=%.4f g_s=%.4f"
          % (blocks, gate, g["g_z"], g["g_s"]), flush=True)

    if lora and rank > 0:
        n = inject_lora(model.structure_module, rank=rank, alpha=alpha,
                        sigma_cond=sigma_cond)
        # inject_lora builds fresh A/B (and sigma_mlp) parameters with no device
        # argument, so they land on CPU while the rest of the module is on the
        # GPU. Without this the first matmul dies with "found at least two
        # devices, cuda:0 and cpu".
        model.structure_module.to(dev)
        lw = {k[len("structure_module."):]: v for k, v in sd.items()
              if k.startswith("structure_module.")}
        got = model.structure_module.load_state_dict(lw, strict=False)
        # every LoRA tensor in the checkpoint must have landed
        want = [k for k in lw if k.endswith((".A", ".B")) or "sigma_mlp" in k]
        still = [k for k in want if k in set(got.unexpected_keys)]
        if still:
            raise SystemExit("LoRA tensors did not load: %s" % still[:4])
        if not want:
            raise SystemExit("--lora requested but the checkpoint holds no LoRA "
                             "tensors; refusing to score a mislabelled run")
        print("[mgd] LoRA: %d projections wrapped (rank %d, alpha %g, "
              "sigma_cond=%s), %d tensors loaded"
              % (n, rank, alpha, sigma_cond, len(want)), flush=True)
    else:
        print("[mgd] LoRA: disabled", flush=True)

    _MGD["adapter"] = adapter

    # wrap the INSTANCE, not the class
    pf = model.pairformer_module
    inner = getattr(pf, "_orig_mod", pf)          # torch.compile unwrap
    orig = inner.forward

    def wrapped(s, z, mask=None, pair_mask=None, use_kernels=False, **kw):
        s2, z2 = orig(s, z, mask=mask, pair_mask=pair_mask,
                      use_kernels=use_kernels, **kw)
        i = _MGD["n"]
        _MGD["n"] = i + 1
        if _MGD["target"] is not None and i == _MGD["target"]:
            with torch.no_grad():
                sa, za = _MGD["adapter"](s2, z2, mask=mask, pair_mask=pair_mask,
                                         use_kernels=False)
            _MGD["applied"] += 1
            if args.selfcheck:
                _MGD["dz"].append(float((za - z2).abs().mean()))
                _MGD["ds"].append(float((sa - s2).abs().mean()))
            return sa, za
        return s2, z2

    inner.forward = wrapped
    _MGD["installed"] = True


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--adapter-ckpt", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=1,
                    help="fallback only; the checkpoint's value wins")
    ap.add_argument("--gate", default="scalar",
                    help="fallback only; the checkpoint's value wins")
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="fallback only; the checkpoint's value wins")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-sigma-cond", action="store_true")
    ap.add_argument("--selfcheck", action="store_true",
                    help="report |delta z| the adapter applies, and assert it "
                         "fired exactly once per forward")
    args, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        raise SystemExit("pass the boltz predict arguments after `--`")

    import torch                                          # noqa: F401
    import boltz.model.models.boltz2 as B2

    orig_forward = B2.Boltz2.forward

    def patched(self, feats, recycling_steps=0, **kw):
        if not _MGD["installed"]:
            _build(self, args)
        _MGD["target"] = recycling_steps      # 0-indexed: the last call
        _MGD["n"] = 0
        before = _MGD["applied"]
        out = orig_forward(self, feats, recycling_steps=recycling_steps, **kw)
        if args.selfcheck and _MGD["applied"] - before != 1:
            raise SystemExit("adapter fired %d times in one forward (expected 1) "
                             "- the recycling accounting is wrong"
                             % (_MGD["applied"] - before))
        return out

    B2.Boltz2.forward = patched
    print("[mgd] patched Boltz2.forward; adapter will fire on the final "
          "recycling call only", flush=True)

    from boltz.main import cli
    sys.argv = ["boltz"] + list(rest)
    try:
        cli(standalone_mode=False)
    finally:
        if _MGD["dz"]:
            import statistics as st
            print("[mgd] selfcheck: applied %d times, mean |dz| %.5f, "
                  "mean |ds| %.5f" % (_MGD["applied"], st.mean(_MGD["dz"]),
                                      st.mean(_MGD["ds"])), flush=True)
        else:
            print("[mgd] adapter applied %d times" % _MGD["applied"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
