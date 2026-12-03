"""
Fly_Brain7_malecns.py - Run Fly_Brain6, unchanged, on one hemisphere of the male CNS
connectome (male-cns v1.0) instead of the hemibrain.

Fly_Brain6 and Fly_Brain5 are not edited. This file only points Fly_Brain5.load_data
at the male CNS files (built by fetch_malecns.py and fetch_malecns2.py) and renames
the output CSV so it cannot overwrite a hemibrain result.

  --side left|right   which hemisphere (each is an independent replicate)
  --pam  mb|all       which measured PAM share becomes the label:
                        mb  = dopamine synapses inside the mushroom body only (default;
                              the compartment where dopamine acts on KC->MBON synapses)
                        all = anywhere on the MBON (the hemibrain method)
Every other option is passed to Fly_Brain6 unchanged (--labels graded, --inputs clean,
--eta, --rho, --seed_start, --seeds, --check, ...).

How the PAM choice works: a folder malecns/<side>_pam<mb|all>/ is made holding copies
of the four input files, with dan_mbon.npz's pam_share set to the chosen share.
Binary labels then use share >= 0.5, graded labels use the share itself.

Run:
  python3.13 Fly_Brain7_malecns.py --side left --check --inputs clean --labels graded
"""
import os
import sys
import glob
import shutil
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--side", choices=["left", "right"], required=True)
    pre.add_argument("--pam", choices=["mb", "all"], default="mb")
    mine, rest = pre.parse_known_args()
    src = os.path.join(HERE, "malecns", mine.side)
    data_dir = os.path.join(HERE, "malecns", f"{mine.side}_pam{mine.pam}")
    os.makedirs(data_dir, exist_ok=True)
    for f in ["kc_mbon_adjacency.npz", "pn_kc_adjacency.npz", "kc_other_input.csv"]:
        shutil.copy2(os.path.join(src, f), os.path.join(data_dir, f))
    v = dict(np.load(os.path.join(src, "dan_mbon.npz"), allow_pickle=True))
    if mine.pam == "mb":
        share = v["pam_share_mb"].astype(float).copy()
        gap = np.isnan(share)                    # no DAN synapse inside the MB: fall back
        share[gap] = v["pam_share"][gap]
        if gap.any():
            print(f"(MB-only share missing for {gap.sum()} MBON(s); used the all-synapse share)")
        v["pam_share"] = share
    assert not np.isnan(v["pam_share"]).any(), "an MBON has no DAN input at all"
    np.savez(os.path.join(data_dir, "dan_mbon.npz"), **v)
    os.environ["FLY7_DATA_DIR"] = data_dir       # inherited by the worker processes
    sys.argv = [sys.argv[0]] + rest              # Fly_Brain6 parses the rest
else:
    data_dir = os.environ["FLY7_DATA_DIR"]       # worker process

# Runs in the main process AND in every worker (on macOS each worker re-imports this
# file), so all of them load the male CNS files.
import Fly_Brain5 as fb5   # noqa: E402
fb5.HERE = data_dir
import Fly_Brain6 as fb6   # noqa: E402

if __name__ == "__main__":
    before = set(glob.glob(os.path.join(HERE, "fly_brain6_*.csv")))
    print(f"MALE CNS, {mine.side} hemisphere, PAM share: {mine.pam}  (data: {data_dir})")
    D = fb5.load_data(clean_labels="clean" in " ".join(rest))
    print(f"  {D['M'].shape[0]} KCs ({D['visual'].sum()} non-odor), {D['M'].shape[1]} MBONs kept, "
          f"{D['reward_mbon'].sum()} reward-labeled; MBON33 share "
          f"{[round(float(p), 2) for n, p in zip(D['mbon_names'], D['pam_share']) if str(n).startswith('MBON33')]}")
    fb6.main()
    for f in sorted(set(glob.glob(os.path.join(HERE, "fly_brain6_*.csv"))) - before):
        new = os.path.join(HERE, os.path.basename(f).replace(
            "fly_brain6_", f"fly_brain7_malecns_{mine.side}_pam{mine.pam}_"))
        os.replace(f, new)
        print(f"Saved {os.path.basename(new)}")
