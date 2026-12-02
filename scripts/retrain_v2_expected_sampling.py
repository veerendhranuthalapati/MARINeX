"""CPU, metadata-only decisions: no image loading, model creation or CUDA calls."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.data.real.retrain_sampling import SceneSampler, choose_crop, load_tables, sha256
from ml.training.retrain_runtime import atomic_json, utcnow


class Decisions:
    def __init__(self, table):
        self.items = [{"sample_id": s} for s in table["scenes"]]
        self._epoch = 0
    def __len__(self):
        return len(self.items)*4


def simulate(table, worker_seed_fix=True, weighted=True, epochs=20):
    ds = Decisions(table)
    sampler = SceneSampler(ds, table, 42)
    legacy = np.random.RandomState(42)
    epochs_out = []
    for epoch in range(1, epochs+1):
        ds._epoch = epoch
        rng = np.random.RandomState(42 + epoch*10_007) if worker_seed_fix else legacy
        if weighted:
            indices = list(sampler)
        else:
            indices = np.random.RandomState(42+epoch).permutation(len(ds)) % len(ds.items)
        counts, positive_pixels, blob_crops = Counter(), 0, 0
        for index in indices:
            sc = table["scenes"][ds.items[index]["sample_id"]]
            crop, draw = choose_crop(rng, positive=sc["positive"], hard_negative=sc["hard_negative"],
                                     uniform=sc["uniform"], positive_fraction=.5, hard_negative_fraction=.5,
                                     height=sc["height"], width=sc["width"], tile=256,
                                     hardneg_weight=table["hardneg_weight"], weighted=weighted)
            counts[sc["klass"]] += 1
            counts[draw] += 1
            if sc["klass"] == "oil" and draw == "positive_window": counts["oil_positive_windows"] += 1
            positive_pixels += crop[2] or 0
            blob_crops += bool(crop[3])
            if not worker_seed_fix:
                rng.rand(); rng.rand(); rng.randint(0,4)  # legacy geometric augmentation shares RNG
        epochs_out.append(dict(epoch=epoch,total_crops=len(indices), crops_hard_negative=counts["hard_negative"],
                               crops_lookalike=counts["lookalike"], crops_oil=counts["oil"], crops_no_oil=counts["no_oil"],
                               positive_fraction=positive_pixels/(len(indices)*256*256) if weighted else None,
                               zero_overlap_blob_crop_share=blob_crops/len(indices) if weighted else None,
                               oil_positive_window_fraction=counts["oil_positive_windows"]/counts["oil"]))
    return epochs_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", required=True)
    parser.add_argument("--blobs", required=True)
    parser.add_argument("--out", default=str(ROOT/"experiments/real_s1/v2_R1/expected_sampling.json"))
    args = parser.parse_args()
    split = json.loads((ROOT/"data/splits/real_s1_v1_split.json").read_text())
    split_map = {sid: sp.upper() for sp, ids in split["splits"].items() for sid in ids}
    table = load_tables(args.tables, args.blobs, split_map, 3., 2.)
    fixed = simulate(table)
    same_weights_off = simulate(table, worker_seed_fix=False)
    a2_reference_sim = simulate(table, worker_seed_fix=False, weighted=False)
    intervals = {}
    for key in fixed[0]:
        if key == "epoch": continue
        values = np.asarray([r[key] for r in fixed], dtype=float)
        half = float(student_t.ppf(.9995,19)*values.std(ddof=1)*np.sqrt(1+1/20))
        intervals[key] = dict(mean=float(values.mean()), interval_99_9=[max(0.,float(values.mean()-half)),float(values.mean()+half)],
                              empirical_range=[float(values.min()),float(values.max())])
    off_hn = [r["crops_hard_negative"] for r in same_weights_off]
    ref_hn = [r["crops_hard_negative"] for r in a2_reference_sim]
    trusted = all(856 <= n <= 915 for n in off_hn)
    result = dict(created_utc=utcnow(), before_training=True, epochs_simulated=20, seed=42,
                  table_sha256=sha256(args.tables), intervals=intervals, fixed_epochs=fixed,
                  worker_seed_fix_off_same_weights=same_weights_off, a2_recipe_decisions=a2_reference_sim,
                  a2_reference=dict(crops_hard_negative=[856,915],positive_fraction=[.0353,.0385],total_crops=7192),
                  simulation_trustworthy_as_gate=trusted,
                  self_check=dict(weighted_off_hn_range=[min(off_hn),max(off_hn)], a2_recipe_hn_range=[min(ref_hn),max(ref_hn)],
                                  reason="Same-weight OFF check must reproduce 856..915; otherwise use prescribed fallback. Legacy arbitrary-origin pixel fraction cannot be measured from tile counts alone."),
                  interval_method="20-epoch Student-t 99.9% prediction interval, approximately normal; not a precise empirical tail estimate",
                  rules=["Use every simulated interval only if E4 self-check passes.",
                         "Oil positive-window share must be strictly between 0 and 1 in both epochs.",
                         "Relative hard-negative change abs(ep2-ep1)/ep1 < 0.10.",
                         "Absolute positive pixel fraction change < 0.005 (0.5 percentage points).",
                         "If E4 fails, gate only on the last three no-flip / mixed-branch rules; intervals remain descriptive."],
                  sampling_mass=dict(max_scene_extra_share=table["max_scene_extra_mass_share"], hardneg_weight=3, lookalike_weight=2),
                  crop_grid_note="Opt-in weighted uniform branch selects measured 256x256 nonoverlapping tiles; positive and dark-window candidates retain their original 128px-stride origins. Default sampler remains unchanged.")
    out = Path(args.out)
    if (out.parent/"checkpoints/checkpoint_last.pt").exists() or (out.parent/"config.yaml").exists() or out.exists():
        raise SystemExit("Expected gate is immutable: refusing to write after training or overwrite a gate")
    atomic_json(out,result)
    print(json.dumps({"intervals":intervals,"self_check":result["self_check"],"trusted":trusted,"out":str(out)},indent=2))


if __name__ == "__main__": main()
