import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("results_seeds")
SEEDS = [50, 51, 52, 53, 54]
SETUPS = ["6p_2h", "12p_8h"]
VERSIONS = ["no_stretch", "stretch"]
METRIC = "mean_episode_reward"

def load(version, setup, seed, agent):
    path = ROOT / version / f"{setup}_a10_s{seed}" / agent / "metrics.json"
    return json.loads(path.read_text())[METRIC]

for version in VERSIONS:
    for setup in SETUPS:
        ppo = np.array([load(version, setup, s, "ppo") for s in SEEDS])
        rot = np.array([load(version, setup, s, "rotation") for s in SEEDS])

        d = ppo - rot
        n = len(d)
        df = n - 1
        d_mean = d.mean()
        se = d.std(ddof=1) / np.sqrt(n)
        t = d_mean / se
        p = 2 * stats.t.sf(abs(t), df)
        t_crit = stats.t.ppf(0.975, df)

        print(f"{version} | {setup}: p = {p}")