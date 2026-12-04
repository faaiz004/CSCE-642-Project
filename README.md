# PPO vs. Rotational Grazing

This project trains a PPO agent (Stable-Baselines3) to move herds between paddocks. It compares the agent against a fixed rotational-grazing baseline on the same farm configuration.

## Setup

- **Python:** 3.12 or newer (pinned to 3.12 in `.python-version`)
- **Package manager:** [uv](https://docs.astral.sh/uv/)

From the project root, install the dependencies (gymnasium, stable-baselines3, numpy, scipy, matplotlib) into `.venv`:

```bash
uv sync
```

Every command below is run from the project root through `uv run`, so you don't need to activate the virtual environment.

## Commands

### Quick start: one comparison (3 paddocks, 1 herd)

This one command trains PPO on the 3-paddock, 1-herd farm and then evaluates both PPO and rotational grazing on that farm. It uses the same hyperparameters as Experiment 1: 1M timesteps, one-hot observations, no stretch goal, 10 animals per herd, 60-day episodes, rain threshold 0.25, overgrazing threshold 900, reward weights (1, 1, 1), and 60 evaluation episodes. The model and the results are both saved under `quickstart/3p_1h_1m/`.

```bash
uv run python run.py --env_type baseline --train true --evaluate true --one_hot true --stretch_goal false \
  --timesteps 1000000 \
  --savepath quickstart/3p_1h_1m/model/ppo_3p_1h_1m_one_hot \
  --eval_save_path quickstart/3p_1h_1m
```

Output layout:

```
quickstart/3p_1h_1m/
├── model/
│   ├── ppo_3p_1h_1m_one_hot.zip                 # trained PPO policy
│   └── ppo_3p_1h_1m_one_hot_vecnormalize.pkl    # observation normalisation stats (needed to evaluate)
├── ppo/metrics.json                             # PPO evaluation
└── rotation/metrics.json                        # rotational-grazing evaluation
```

To evaluate the saved model again without retraining, run:

```bash
uv run python run.py --env_type baseline --train false --evaluate true --one_hot true --stretch_goal false \
  --loadpath quickstart/3p_1h_1m/model/ppo_3p_1h_1m_one_hot \
  --eval_save_path quickstart/3p_1h_1m
```

### Experiment 1: farm sizes, with and without the stretch goal

```bash
uv run python experiments.py
```

This runs train + evaluate for five farm configurations: 3p/1h, 6p/2h, 8p/4h, 12p/8h and 24p/8h. It runs each one twice:

| Variant | Models saved to | Results saved to |
|---|---|---|
| No stretch goal | `models/ppo_<P>p_<H>h_1m_one_hot` | `results/<P>p_<H>h_1m/` |
| Stretch goal | `models_stretch/ppo_<P>p_<H>h_1m_one_hot` | `results_stretch/<P>p_<H>h_1m/` |

That is 10 runs of 1M timesteps each, so expect it to take a long time.

### Experiment 2: seed and herd-size sweeps

```bash
uv run python experiments_seed_animals.py
```

This script uses the 6p/2h and 12p/8h farms, with and without the stretch goal, and runs two sweeps:

- **Seed sweep:** 10 animals per herd, training seeds 50–54. The evaluation seed is `1000 + seed` and the growth seed is `2000 + seed`.
- **Animal-count sweep:** seed 0, with 5, 10, 15, 20 and 25 animals per herd.

Models are saved to `models_seeds/<stretch|no_stretch>/ppo_<P>p_<H>h_a<animals>_s<seed>`. Results are saved to `results_seeds/<stretch|no_stretch>/<P>p_<H>h_a<animals>_s<seed>/`. If a run already has both `ppo/metrics.json` and `rotation/metrics.json`, it is skipped, so you can stop the script and start it again.

After the seed sweep finishes, run a paired t-test on PPO vs. rotation reward across the 5 seeds:

```bash
uv run python t_test.py
```

> Note: the results from the report are committed in `results_seeds_animals/`, but the scripts write to and read from `results_seeds/`. To run `t_test.py` on the committed results, rename the folder or change `ROOT` in `t_test.py`.

## Checking the output

Each run writes two files: `<results folder>/ppo/metrics.json` and `<results folder>/rotation/metrics.json`. Both have the same fields, and each field is averaged over 60 evaluation episodes:

| Field | Meaning |
|---|---|
| `mean_episode_reward` | Mean total reward per episode (the main comparison metric) |
| `std_episode_reward` | Standard deviation of episode reward |
| `average_forage_kg_dm_per_ha` | Mean forage across all paddocks and days |
| `average_forage_per_paddock_kg_dm_per_ha` | Mean forage for each paddock |
| `herd_days_per_paddock` | Total days each herd spent in each paddock, summed over all episodes |
| `mean_episode_forage_eaten_kg_dm` | Forage eaten per episode |
| `mean_episode_distance_moved` | Herd movement per episode |
| `mean_episode_paddock_days_below_threshold` | Paddock-days below the overgrazing threshold per episode |
| `mean_episode_pugging_events` / `mean_soil_damage` | Soil-damage metrics (only non-zero with the stretch goal) |

### Reward difference

**Reward difference = PPO `mean_episode_reward` − rotation `mean_episode_reward`.**

- **Positive:** PPO earned a higher mean episode reward than rotational grazing.
- **Negative:** rotational grazing did better.

To print it for the quick-start run (change the path for any other results folder):

```bash
uv run python -c "
import json
d = 'quickstart/3p_1h_1m'
p = json.load(open(f'{d}/ppo/metrics.json'))['mean_episode_reward']
r = json.load(open(f'{d}/rotation/metrics.json'))['mean_episode_reward']
print(f'PPO: {p:.2f}  Rotation: {r:.2f}  Difference: {p - r:+.2f}')
"
```

## Use of AI tools

I used Claude Code (Anthropic, 2026) to generate `t_test.py`, `experiments.py`, `experiments_seed_animals.py`, and `README.md` under my direction. I wrote most of the remaining code myself. I used Claude Code to clarify syntax and occasionally incorporated individual lines it suggested.

I wrote the report and used ChatGPT (OpenAI, 2026) to help draft and revise selected passages, interpret the results, and review the README. We also used ChatGPT to identify papers for the literature review and checked the references to the best of our ability.

### AI tool references

- Anthropic (2026). [Claude Code](https://claude.com/product/claude-code).
- OpenAI (2026). [ChatGPT](https://chatgpt.com/).
