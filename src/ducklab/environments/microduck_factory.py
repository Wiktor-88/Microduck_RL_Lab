from __future__ import annotations
from dataclasses import asdict
from typing import Any

import torch

from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from .scene_cfg import MicroduckSceneCfg, SURFACE
from .simulation_cfg import SIMULATION_CFG
from .rewards import reward, RewardCfg

class MicroduckEnv:
    '''
    To be written
    '''

    def __init__(self,
                num_envs: int = 4,                  #How many paraell simulations at the same time
                surface: str = 'normal',            #What surface
                reward_cfg: RewardCfg | None = None,
                decimation: int = 2,                #Physics substeps per agents's action step
                episode_len: int = 50,              #Episode length in seconds
                action_scale: float = 0.25,         #Max joint rotation in an action [rad]
                terminal_height: float = 0.07     #When will we decide a duck has fallen
                ) -> None:

        self.num_envs = num_envs
        self.env_spacing = 2.0 #for saving env setting

        self.sim = SimulationContext(SIMULATION_CFG)

        scene_cfg = MicroduckSceneCfg(num_envs= num_envs, env_spacing=2.0)
        scene_cfg.terrain.physics_material = SURFACE[surface]
        self.surface = surface #for saving env setting
        self.surface_material = SURFACE[surface] #for saving env setting

        self.scene = InteractiveScene(scene_cfg)

        self.sim.reset()

        self.robot = self.scene["robot"]
        self.device = torch.device(self.robot.device)

        self.action_dim = int(self.robot.num_joints)
        self.action_scale = action_scale
        self.prev_actions = torch.zeros((num_envs, self.action_dim), device= self.device, dtype=torch.float32)

        '''
        OBS: 
        linear_velocity [3], angular_velocity [3], projected_gravity [3], commanded_velocity [3]
        joint_deviation [act_dim], joint_velocity [act_dim], previous_joints [act_dim], 
        '''
        self.obs_dim = 3*4 + 3 * self.action_dim 

        self.vel_cmd = torch.tensor((0.25, 0.0, 0.0), device= self.device, dtype=torch.float32).repeat(num_envs, 1) #for every env

        self.dt = float(self.sim.get_physics_dt())
        self.decimation = decimation
        self.action_dt = self.dt * self.decimation

        self.episode_len_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.max_episode_len = int(episode_len / self.action_dt)
        self.episode_len_s = episode_len 

        self.reward_cfg = reward_cfg or RewardCfg()

        self.terminal_height = terminal_height


    def _get_obs(self):

        d = self.robot.data

        return torch.cat(
            (
                d.root_lin_vel_b,                   # (N, 3)
                d.root_ang_vel_b,                   # (N, 3)
                d.projected_gravity_b,              # (N, 3)
                self.vel_cmd,                       # (N, 3)
                d.joint_pos - d.default_joint_pos,  # (N, act_dim)
                d.joint_vel,                        # (N, act_dim)
                self.prev_actions                   # (N, act_dim)
            ),
            dim=1
        )

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        '''
        Resets selected ducks (that have fallen), without interrupting those that are alive.
        '''

        self.robot.reset(env_ids=env_ids)

        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)

        self.prev_actions[env_ids] = 0.0
        self.episode_len_buf[env_ids] = 0


    def reset(self) -> tuple[dict[str, torch.Tensor], dict]:

        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_idx(all_ids)

        self.scene.write_data_to_sim()
        self.scene.update(0.0)

        return {"policy": self._get_obs()}, {}
    
    def step(self, actions: torch.Tensor)-> tuple[
        dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict
    ] :
        raw_actions = actions.to(self.device, dtype=torch.float32)

        clipped_actions = torch.clamp(raw_actions, -1, 1)

        '''
        What the agent would like the joint position to be (relative to base pos).
        joint_targets = base_joint_pos + action_scle * clipped_action
        clipped_action = 1.0 -> target: 0.25 radians relative to base position (for action_scale = 0.25).
        clipped_action = 0.0 -> target: stay in the base position .
        '''
        joint_targets = self.robot.data.default_joint_pos + self.action_scale * clipped_actions


        """Updating physics after an action(s) - 'decimation' physics substeps per policy action."""
        for _ in range(self.decimation):
            self.robot.set_joint_position_target(joint_targets) #Buffers targets to isaaclab
            self.scene.write_data_to_sim() #Pushes targets to physics engine
            self.sim.step(render=False) #Calculates physics simulation - updates robots' state
            self.scene.update(self.dt) #Reads updated state into isaaclab buffers

        self.episode_len_buf += 1

        d = self.robot.data

        """Travelled x distance relative to each envs' spawn origin."""
        pos_x = (d.root_pos_w[:, 0] - self.scene.env_origins[:, 0]).clone()

        """Ducks that are classified as fallen."""
        terminated = (d.projected_gravity_b[:, 2] > -0.5) | (
            d.root_pos_w[:, 2] < self.terminal_height
        )

        """Ducks that have survived but episode has come to an end."""
        truncated = (self.episode_len_buf >= self.max_episode_len) & (~terminated)

        rewards = reward(
            lin_vel_b= d.root_lin_vel_b,
            ang_vel_b= d.root_ang_vel_b,
            vel_cmd= self.vel_cmd,
            raw_actions= raw_actions,
            actions= clipped_actions,
            prev_actions= self.prev_actions,
            terminated= terminated,
            params= self.reward_cfg,
            dt= self.action_dt
        )

        """Update previous actions."""
        self.prev_actions.copy_(clipped_actions)

        """State before resetting failed ducks."""
        terminal_obs = self._get_obs()


        """Get ids of ducks that are finished (terminated or truncated)."""
        done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1)

        """There are ducks that have finished."""
        if done_ids.numel() > 0:
            """Reset finished ducks' state"""
            self._reset_idx(done_ids)
            self.scene.write_data_to_sim() 
            self.scene.update(0.0)

            next_obs = self._get_obs()

        else:
            """We can reuse this since no env was reset."""
            next_obs = terminal_obs

        info = {"final_observation": terminal_obs, "pos_x": pos_x}

        return {"policy": next_obs}, rewards, terminated, truncated, info

    def get_config(self) -> dict[str, Any]:
        """
        Get all info about env to navigate training configurations.
        """

        mat = self.surface_material
        physics_material = {
            k: float(val) if (val := getattr(mat, k, None)) is not None else None
            for k in ("static_friction", "dynamic_friction", "restitution")
        }

        return {
            "env": {
                "num_envs": int(self.num_envs),
                "env_spacing": float(self.env_spacing),
                "surface": str(self.surface),
                "physics_material": physics_material,
                "gravity": [float(x) for x in self.sim.cfg.gravity],
                "dt": float(self.dt),
                "action_dt": float(self.action_dt),
                "decimation": int(self.decimation),
                "episode_len_s": float(self.episode_len_s),
                "max_episode_len": int(self.max_episode_len),
                "obs_dim": int(self.obs_dim),
                "action_dim": int(self.action_dim),
                "action_scale": float(self.action_scale),
                "terminal_height": float(self.terminal_height),
                "vel_cmd": [float(x) for x in self.vel_cmd[0].tolist()],
                "default_root_pos": [
                    float(x) for x in self.robot.data.default_root_state[0].tolist()
                ],
                "default_joint_pos": [
                    float(x) for x in self.robot.data.default_joint_pos[0].tolist()
                ],
                "joint_names": list(self.robot.joint_names)
            },
            "reward": {k: float(v) for k,v in asdict(self.reward_cfg).items()}
        }


