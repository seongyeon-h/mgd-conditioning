#!/usr/bin/env python
"""On-the-fly boltz featurisation, with cropping done the way boltz does it.

Caching featurised tensors was measured at 138–286 GB for 1,019 rows (one-hot
`ref_atom_name_chars`, `ref_element`, `atom_to_token` all scale as
atoms x tokens). The processed structures they are built from total 40 MB and
featurising one takes ~1.07 s, hideable behind dataloader workers. So nothing is
cached.

**Cropping.** An earlier version of this file refused to crop, on the belief
that subsetting `atom_to_token` and the one-hot index maps was too error-prone.
That was wrong, and the reason is the ORDER of operations. Boltz crops BEFORE
featurising:

    tokenized = tokenizer.tokenize(input_data)
    tokenized = cropper.crop(tokenized, max_tokens=...)     # subset TOKENS
    features  = featurizer.process(tokenized, ...)          # maps built fresh

so no index is ever remapped — the featuriser builds every map from the cropped
token set. `BoltzCropper.crop` is literally `token_data[sorted(cropped)]` plus a
bond filter, and each token keeps its ORIGINAL `token_idx`. That last part is
what makes this usable here: the same indices slice our full-size cached z, so
trunk features and atom features stay aligned.

We pass our own token selection rather than calling `BoltzCropper`, because
`_select` is already measured to keep the ligand in 771/771 crops and to hold
100% of pocket residues, whereas the stock cropper knows nothing about our glue.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Lock

import numpy as np


class BoltzFeaturiser:
    """Tokenise → optionally subset tokens → featurise, keyed by complex id.

    Built lazily so each DataLoader worker makes its own (the underlying loaders
    hold file handles and RDKit mols that do not survive forking), and guarded
    by a lock because Lightning may touch it from more than one thread.
    """

    def __init__(self, processed: Path, mol_dir: Path, allow: Path = None):
        self.processed = Path(processed)
        self.mol_dir = Path(mol_dir)
        # Complexes whose ground truth was actually written. The rest keep zero
        # coordinates with `is_present` all True, which would train every atom
        # toward the origin without raising anything.
        self.allow = None
        ap = allow or (self.processed / "processed" / "structures" / "_filled.json")
        if Path(ap).exists():
            import json
            self.allow = set(json.loads(Path(ap).read_text()))
        self._ready = False
        self._lock = Lock()

    def _build(self):
        from boltz.data import const
        from boltz.data.module.inferencev2 import load_input
        from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
        from boltz.data.feature.featurizerv2 import Boltz2Featurizer
        from boltz.data.types import Manifest
        from boltz.data.mol import load_canonicals, load_molecules

        pdir = self.processed / "processed"
        self._manifest = Manifest.load(pdir / "manifest.json")
        self._rec = {r.id: r for r in self._manifest.records}
        self._dirs = dict(
            target_dir=pdir / "structures",
            msa_dir=pdir / "msa",
            constraints_dir=(pdir / "constraints") if (pdir / "constraints").exists() else None,
            template_dir=(pdir / "templates") if (pdir / "templates").exists() else None,
            extra_mols_dir=(pdir / "mols") if (pdir / "mols").exists() else None,
        )
        self._load_input = load_input
        self._tok = Boltz2Tokenizer()
        self._feat = Boltz2Featurizer()
        self._load_molecules = load_molecules
        self._canon = load_canonicals(self.mol_dir)
        self._const = const
        self._ready = True

    def ready(self):
        if not self._ready:
            with self._lock:
                if not self._ready:
                    self._build()

    def has(self, cid: str) -> bool:
        if self.allow is not None and cid not in self.allow:
            return False
        self.ready()
        return cid in self._rec

    def n_tokens(self, cid: str):
        """Token count before cropping — used to check the cache agrees."""
        self.ready()
        t = self._tok.tokenize(self._load_input(record=self._rec[cid],
                                                affinity=False, **self._dirs))
        return len(t.tokens)

    def get(self, cid: str, keep_idx=None, seed: int = 0):
        """Featurised dict for one complex, unbatched.

        `keep_idx` is a sequence of ORIGINAL token indices to keep — exactly the
        indices used to slice the cached z, so the two views agree. Returns
        (features, token_idx_kept) or None when the complex has no ground truth.
        """
        if self.allow is not None and cid not in self.allow:
            return None
        self.ready()
        rec = self._rec.get(cid)
        if rec is None:
            return None

        data = self._load_input(record=rec, affinity=False, **self._dirs)
        tokenized = self._tok.tokenize(data)

        if keep_idx is not None:
            keep = np.asarray(sorted(int(i) for i in keep_idx))
            tokens = tokenized.tokens
            sel = np.isin(tokens["token_idx"], keep)
            if not sel.any():
                return None
            tokens = tokens[sel]
            bonds = tokenized.bonds
            if bonds is not None and len(bonds):
                bonds = bonds[np.isin(bonds["token_1"], keep)
                              & np.isin(bonds["token_2"], keep)]
            tokenized = replace(tokenized, tokens=tokens, bonds=bonds)

        mols = dict(self._canon)
        mols.update(data.extra_mols)
        need = set(tokenized.tokens["res_name"].tolist()) - set(mols)
        if need:
            mols.update(self._load_molecules(self.mol_dir, need))

        # the featuriser iterates these, so None is not accepted even when
        # there are no constraints — mirror what the inference dataset reads
        # off the record and fall back to empty lists
        opts = getattr(rec, "inference_options", None)
        pocket = getattr(opts, "pocket_constraints", None) if opts else None
        contact = getattr(opts, "contact_constraints", None) if opts else None

        feats = self._feat.process(
            tokenized, molecules=mols,
            random=np.random.default_rng(seed),
            training=False, max_atoms=None, max_tokens=None,
            max_seqs=self._const.max_msa_seqs, pad_to_max_seqs=False,
            single_sequence_prop=0.0, compute_frames=True,
            inference_pocket_constraints=pocket or [],
            inference_contact_constraints=contact or [],
            compute_constraint_features=True,
            compute_affinity=False)
        return feats, np.asarray(tokenized.tokens["token_idx"])
