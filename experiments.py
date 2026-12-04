import subprocess

# (paddocks, herds); 3p_1h uses the hard-coded baseline env
setups = [(3, 1), (6, 2), (8, 4), (12, 8), (24, 8)]
# stretch_goal flag -> (models folder, results folder)
variants = {"false": ("models", "results"), "true": ("models_stretch", "results_stretch")}

for stretch, (model_dir, result_dir) in variants.items():
    for paddocks, herds in setups:
        name = f"{paddocks}p_{herds}h_1m"
        if (paddocks, herds) == (3, 1):
            env_args = "--env_type baseline"
        else:
            env_args = (
                f"--env_type custom --num-of-paddocks {paddocks} --num-of-herds {herds} --animal-per-herd 10 "
                f"--area-per-paddock 1 --episode-length 60 --rain-thresh 0.25 --over-grazing-thresh 900 --reward-weights 1 1 1"
            )
        command = (
            f"uv run python run.py {env_args} --train true --evaluate true --one_hot true --stretch_goal {stretch} "
            f"--timesteps 1000000 --savepath {model_dir}/ppo_{paddocks}p_{herds}h_1m_one_hot "
            f"--eval_save_path {result_dir}/{name}"
        )
        print(f"===== {command} =====", flush=True)
        subprocess.run(command, shell=True)
