import subprocess

paddocks = 12
# total animals is kept at 80 so only the number of herds (the action space) changes, not total grazing pressure
# (herds, animals per herd)
herd_options = [(2, 40), (4, 20), (8, 10)]   
seeds = [50, 51, 52]

for herds, animal in herd_options:
    for s in seeds:
        name = f"{paddocks}p_{herds}h_a{animal}_s{s}"
        command = (
            f"uv run python run.py --env_type custom --train true --evaluate true --one_hot true --stretch_goal true "
            f"--num-of-paddocks {paddocks} --num-of-herds {herds} --animal-per-herd {animal} --area-per-paddock 1 "
            f"--episode-length 60 --rain-thresh 0.25 --over-grazing-thresh 900 --reward-weights 1 1 1 --timesteps 1000000 "
            f"--train-seed {s} --eval-seed {1000 + s} --growth_seed {2000 + s} "
            f"--savepath models_outputspace/ppo_{name} --eval_save_path results_outputspace/{name}"
        )
        print(f"===== {name} =====", flush=True)
        subprocess.run(command, shell=True)