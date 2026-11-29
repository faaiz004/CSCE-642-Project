import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environment import FarmSimulator
from rl_agent import create_agent
from rotational_grazing_agent import RotationalGrazingAgent
from train_agent import train_agent
from evaluate_agent import evaluate_agent

parser = argparse.ArgumentParser()

parser.add_argument('--env_type', choices=['baseline', 'custom'], required=True)
parser.add_argument('--train', choices=['true', 'false'], default="false")
parser.add_argument('--evaluate', choices=['true','false'], default="false")
parser.add_argument('--verbose', type=int, choices=[0,1,2], default=1)
parser.add_argument('--one_hot', choices=['true','false'], default="false")
parser.add_argument('--stretch_goal', choices=['true', 'false'], default="false")
parser.add_argument('--growth_seed', type=int, default=1)

base_args, _ = parser.parse_known_args()
if base_args.env_type == 'custom':
    parser.add_argument('--num-of-paddocks', type=int, required=True)
    parser.add_argument('--num-of-herds', type=int, required=True)
    parser.add_argument('--animal-per-herd', type=int, required=True)
    parser.add_argument('--area-per-paddock', type=float, required=True)
    parser.add_argument('--episode-length', type=int, required=True)
    parser.add_argument('--b', type=float, default=0.00025)
    parser.add_argument('--r', type=float, default=0.0047)
    parser.add_argument('--rain-thresh', type=float, required=True)
    parser.add_argument('--over-grazing-thresh', type=float, required=True)
    parser.add_argument(
        '--reward-weights',
        type=float,
        nargs=3,
        metavar=('DISTANCE', 'FORAGE', 'OVERGRAZING'),
        required=True,
    )


if base_args.train == "true":
    parser.add_argument('--timesteps',type=int,default=10000)
    parser.add_argument('--savepath', dest='save_path', type=str, default='.')
    parser.add_argument("--train-seed", type=int, default=67)
else:
    parser.add_argument('--loadpath', type=str,required=True)
    parser.add_argument("--train-seed", type=int, default=67)
    

if base_args.evaluate == "true":
    parser.add_argument('--render', choices=['true', 'false'], default="false")
    parser.add_argument('--deterministic', choices=['true', 'false'], default="true")
    parser.add_argument('--evalcount', type=int, default=60)
    parser.add_argument('--eval_save_path', type=str, default='.')
    parser.add_argument("--eval-seed", type=int, default=60)

args = parser.parse_args()


def build_raw_env():
    return DummyVecEnv([lambda: Monitor(farm_environment)])





farm_environment = None
rotational_agent = None
if args.env_type == "baseline":
    farm_environment = FarmSimulator(
        num_of_paddocks=3,
        num_of_herds=1,
        animal_per_herd=10,
        area_per_paddock=1.0,
        episode_length=60,
        b=1 / 4000,
        r=0.0047,
        rain_thresh=0.25,
        over_grazing_thresh=900.0,
        reward_weights=(1.0, 1.0, 1.0),  
        one_hot=(args.one_hot == "true"),
        stretch_goal=(args.stretch_goal == "true"),
        growth_seed=args.growth_seed
    )
    rotational_agent = RotationalGrazingAgent(num_of_herds=1, num_of_paddocks=3, one_hot=(args.one_hot == "true"))
    

elif args.env_type == "custom":
    farm_environment = FarmSimulator(
        num_of_paddocks=args.num_of_paddocks,
        num_of_herds=args.num_of_herds,
        animal_per_herd=args.animal_per_herd,
        area_per_paddock=args.area_per_paddock,
        episode_length=args.episode_length,
        b=args.b,
        r=args.r,
        rain_thresh=args.rain_thresh,
        over_grazing_thresh=args.over_grazing_thresh,
        reward_weights=tuple(args.reward_weights),
        one_hot=(args.one_hot == "true"),
        stretch_goal=(args.stretch_goal == "true"),
        growth_seed=args.growth_seed
    )
    rotational_agent = RotationalGrazingAgent(num_of_herds=args.num_of_herds,  num_of_paddocks=args.num_of_paddocks, one_hot=(args.one_hot == "true"))




if args.train == "true":
    train_env = VecNormalize(build_raw_env(), norm_obs=True, norm_reward=True, gamma=0.99)
    rl_agent = create_agent(train_env, device="cpu", verbose=args.verbose, seed=args.train_seed)
    train_agent(rl_agent, train_env, timesteps=args.timesteps, save_path=args.save_path)
    model_path = args.save_path

else:
    model_path = str(Path(args.loadpath).with_suffix(""))

if args.evaluate == "true":
    ppo_env = VecNormalize.load(model_path + "_vecnormalize.pkl", build_raw_env())
    ppo_env.training = False
    ppo_env.norm_reward = False
    rl_agent = PPO.load(model_path, env=ppo_env, device="cpu")
    rotation_env = build_raw_env()
    for name, agent, agent_env in [("ppo", rl_agent, ppo_env), ("rotation", rotational_agent, rotation_env)]:
        evaluate_agent(
            agent,
            farm_environment,
            eval_env=agent_env,
            render=(args.render == "true"),
            deterministic=(args.deterministic == "true"),
            eval_count=args.evalcount,
            eval_save_path=Path(args.eval_save_path) / name,
            seed=args.eval_seed
        )


