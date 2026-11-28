from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np
import json
from pathlib import Path


def evaluate_agent(agent, env, eval_env, render=False, deterministic = True, eval_count = 60, eval_save_path = '.', seed = None):

    # dummyvecenv is the wrapper SB3 uses to run the farm, creating it here enables us to set our seed
    # eval_env = DummyVecEnv([lambda: Monitor(env)])
    eval_env.seed(seed)
    # _, _ = env.reset()

    daily_snapshots = []
    # stablebaselines enables us to add callback functions that are called after each step. We can use this to collect info for fine grained metrics
    def record_day(context, _globals):
        daily_snapshots.append(context["info"])

    #n_eval_episodes = 60 means that there are a total of 60 episodes we evaluate and as the initial states are stochastic this produces a different result
    mean_reward, mean_std = evaluate_policy(
        agent,
        eval_env,
        n_eval_episodes=eval_count,
        deterministic=deterministic,
        render=render,
        callback=record_day,
    )

    print(f"mean reward = {mean_reward}")
    print(f"mean standard deviation = {mean_std}")

    # Fine grained metrics using
    aggregated_forage_per_day = [info["forage_per_paddock"] for info in daily_snapshots]
    # print(np.array(aggregated_forage_per_day).shape)
    forage_by_day = np.stack(aggregated_forage_per_day)
    # print(forage_by_day.shape)

    herd_locations_by_day = np.stack([info["herd_locations"] for info in daily_snapshots])

    print(f"Average forage across all days and paddocks: {forage_by_day.mean()} in kg DM/ha")
    print(f"Average forage across per paddock across all days: {forage_by_day.mean(axis = 0)} in kg DM/ha")

    herd_counts = {}
    for herd_id in range(env.num_of_herds):
        days_per_paddock = np.bincount(
            herd_locations_by_day[:, herd_id],
            minlength=env.num_of_paddocks,
        )
        herd_counts[f"herd_{herd_id}"] = days_per_paddock.tolist()
        print(f"Herd {herd_id} days grazed per paddock = {days_per_paddock}")
    metrics = {
        "num_episodes": eval_count,
        "mean_episode_reward": float(mean_reward),
        "std_episode_reward": float(mean_std),
        "average_forage_kg_dm_per_ha": float(forage_by_day.mean()),
        "average_forage_per_paddock_kg_dm_per_ha": forage_by_day.mean(axis=0).tolist(),
        "herd_days_per_paddock": herd_counts,
        "mean_episode_forage_eaten_kg_dm": (
            sum(day["forage_eaten_kg_dm"] for day in daily_snapshots) / eval_count
        ),
        "mean_episode_distance_moved": (
            sum(day["distance_moved"] for day in daily_snapshots) / eval_count
        ),
        "mean_episode_paddock_days_below_threshold": (
            sum(day["paddocks_below_threshold"] for day in daily_snapshots) / eval_count
        ),
        "mean_episode_pugging_events": (
            sum(day["pugging_events"] for day in daily_snapshots) / eval_count
        ),
        "mean_soil_damage": (
            sum(day["avg_soil_damage"] for day in daily_snapshots) / len(daily_snapshots)
        ),
    }

    save_dir = Path(eval_save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    with (save_dir / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)