from stable_baselines3 import PPO

# the models are created by the stablebaseline abstraction itself
# it creates two models, actor and a critic. Each model has 2 layers with 64 units by default
# stableBaselines 3 is a very powerful abstraction, it calls farms.reset for us itself so we don't need to. Moreover, automatic reset passes no seed so its stochastic not deterministic.

def create_agent(env, device, verbose, seed=None):
    preliminary_agent = PPO("MlpPolicy", env, device=device, verbose=verbose, seed=seed)
    return preliminary_agent
