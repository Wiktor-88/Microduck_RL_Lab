import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()

parser.add_argument("--surface", choices=["normal", "ice"], default="normal")
AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from src.ducklab.environments.microduck_factory import MicroduckEnv

env = MicroduckEnv(num_envs=4, surface=args.surface)

import torch

obs_dict, _ = env.reset()
obs = obs_dict["policy"]
print(f"[OK] obs shape={tuple(obs.shape)}, nan={torch.isnan(obs).any().item()}")
print(f"[OK] gravity[0]={obs[0, 6:9].tolist()}")
print(f"[OK] origins={env.scene.env_origins.tolist()}")


simulation_app.close()
