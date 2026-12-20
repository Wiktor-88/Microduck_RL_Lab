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

"""
obs = obs_dict["policy"]
print(f"[OK] obs shape={tuple(obs.shape)}, nan={torch.isnan(obs).any().item()}")
print(f"[OK] gravity[0]={obs[0, 6:9].tolist()}")
print(f"[OK] origins={env.scene.env_origins.tolist()}")
"""
"""
falls = 0 

#Testing zero action 
for i in range(30):
    acts = torch.zeros((env.num_envs, env.action_dim), device=env.device)
    obs_dict, reward, term, truan, info = env.step(acts)

    falls += int(term.sum().item())

    for i in (0, 14, 29) or term.any():
        print(
            f"[zero {i:2d}] z={env.robot.data.root_pos_w[0, 2].item():.3f}, "
            f"grav_z={obs_dict['policy'][0, 8].item():.3f}, "
            f"r={reward[0].item():.4f}, term={term.tolist()}, "
            f"nan={torch.isnan(reward).any().item()}"
        )
print(f"[OK] falls (zeros)={falls}")


#Testing random action
rand_acts = torch.empty((env.num_envs, env.action_dim), device= env.device).uniform_(-1, 1)

for i in range(5):
    obs_dict, reward, term, truan, info = env.step(rand_acts)

print(f"[OK] rand rew={reward.tolist()}, shape={tuple(reward.shape)}, nan={torch.isnan(reward).any().item()}")
"""

print(env.get_config())
print("[OK]")
simulation_app.close()
