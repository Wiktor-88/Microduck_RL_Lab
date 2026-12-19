from __future__ import annotations

import torch

from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from .scene_cfg import MicroduckSceneCfg, SURFACE
from .simulation_cfg import SIMULATION_CFG

class MicroduckEnv():
    '''
    '''

    def __init__(self,
                num_envs: int = 4, #How many paraell simulations at the same time
                surface: str = 'normal' #What surface
                ) -> None:

        self.num_envs = num_envs

        self.sim = SimulationContext(SIMULATION_CFG)

        scene_cfg = MicroduckSceneCfg(num_envs= num_envs, env_spacing=2.0)
        scene_cfg.terrain.physics_material = SURFACE[surface]

        self.scene = InteractiveScene(scene_cfg)

        self.sim.reset()

        self.robot = self.scene["robot"]
        self.device = torch.device(self.robot.device)

        self.action_dim = int(self.robot.num_joints)
        self.prev_actions = torch.zeros((num_envs, self.action_dim), device= self.device, dtype=torch.float32)

        '''
        OBS: 
        linear_velocity [3], angular_velocity [3], projected_gravity [3], commanded_velocity [3]
        default_joints [act_dim], previous_joints [act_dim], joint_deviation [act_dim]
        '''
        self.obs_dim = 3*4 + 3 * self.action_dim 

        self.vel_cmd = torch.tensor((0.25, 0.0, 0.0), device= self.device, dtype=torch.float32).repeat(num_envs, 1) #for every env

        self.dt = float(self.sim.get_physics_dt())

        self.episode_len_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)

        """ 
        print(f"[OK] device={self.device}, dt={self.dt}, joints={self.action_dim}")
        print(f"[OK] names={self.robot.joint_names}")
        print(f"[OK] start_z={self.robot.data.default_root_state[0, 2].item():.3f}")
        print(f"[OK] default_q={self.robot.data.default_joint_pos[0].tolist()}")
        """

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
        Resets ducks that have fallen, without interrupting those that are alive.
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
    

