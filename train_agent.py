from pathlib import Path

# training already has exploration because its sampling from an probability dist
def train_agent(agent, vec_env, timesteps, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.learn(total_timesteps=timesteps)
    agent.save(str(save_path))
    # this save the mean and std for features which are then needed for evaluation
    vec_env.save(str(save_path) + "_vecnormalize.pkl")