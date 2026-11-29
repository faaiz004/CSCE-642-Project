import subprocess
from pathlib import Path
# this controls the (paddocks, herds)
setups = [(6, 2), (12, 8)]          
stretch_options = ["true", "false"]
# this does the seed sweep with animals fixed at 10
seeds = [50, 51, 52, 53, 54]             
# this does the animal sweep with seed fixed at 0
animals = [5, 10, 15, 20, 25]       

# each run is (animals per herd, seed)
runs = [(10, s) for s in seeds] + [(a, 0) for a in animals]

for stretch in stretch_options:
    folder = "stretch" if stretch == "true" else "no_stretch"
    for paddocks, herds in setups:
        for animal, s in runs:
            name = f"{paddocks}p_{herds}h_a{animal}_s{s}"
            # this skip the runs that already have both ppo and rotation results
            results = Path(f"results_seeds/{folder}/{name}")
            if (results / "ppo" / "metrics.json").exists() and (results / "rotation" / "metrics.json").exists():
                print(f"===== {folder} {name}: already done, skipping =====", flush=True)
                continue
            command = (
                f"uv run python run.py --env_type custom --train true --evaluate true --one_hot true --stretch_goal {stretch} "
                f"--num-of-paddocks {paddocks} --num-of-herds {herds} --animal-per-herd {animal} --area-per-paddock 1 "
                f"--episode-length 60 --rain-thresh 0.25 --over-grazing-thresh 900 --reward-weights 1 1 1 --timesteps 1000000 "
                f"--train-seed {s} --eval-seed {1000 + s} --growth_seed {2000 + s} "
                f"--savepath models_seeds/{folder}/ppo_{name} --eval_save_path results_seeds/{folder}/{name}"
            )
            print(f"===== {folder} {name} =====", flush=True)
            subprocess.run(command, shell=True)