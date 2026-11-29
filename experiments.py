import subprocess

commands = [
    "uv run python run.py --env_type baseline --train true --evaluate true --one_hot true --stretch_goal false --timesteps 1000000 --savepath models/ppo_3p_1h_1m_one_hot --eval_save_path results/3p_1h_1m",
    "uv run python run.py --env_type custom --train true --evaluate true --one_hot true --stretch_goal false --num-of-paddocks 8 --num-of-herds 4 --animal-per-herd 10 --area-per-paddock 1 --episode-length 60 --rain-thresh 0.25 --over-grazing-thresh 900 --reward-weights 1 1 1 --timesteps 1000000 --savepath models/ppo_8p_4h_1m_one_hot --eval_save_path results/8p_4h_1m",
    "uv run python run.py --env_type custom --train true --evaluate true --one_hot true --stretch_goal false --num-of-paddocks 12 --num-of-herds 8 --animal-per-herd 10 --area-per-paddock 1 --episode-length 60 --rain-thresh 0.25 --over-grazing-thresh 900 --reward-weights 1 1 1 --timesteps 1000000 --savepath models/ppo_12p_8h_1m_one_hot --eval_save_path results/12p_8h_1m",
]

for command in commands:
    print(f"===== {command} =====", flush=True)
    subprocess.run(command, shell=True)