import torch 
from dataclasses import dataclass


def simple_reward(
        velocity_x: torch.Tensor, #we want our robot to go forward
        actions: torch.Tensor,
        fallen: torch.Tensor, #falling is bad
        alive_bonus: float = 0.2, #We are happy the robot is still alive
        falling_penalty: float = 5.0, #We dont like it falling
        energy_weight: float = 0.05
        ) -> torch.Tensor:

    '''A very basic reward function 
    gives positive points to things we like (going forward, managing to mantain balance)
    and penalizing behaviour we'd like to unlearn: rough movements, stumbling'''

    forward_reward = 1.5 * velocity_x
    energy_penalty = energy_weight * torch.sum(actions**2, dim=1)
    termination_penalty = falling_penalty * fallen.float()

    reward = forward_reward+ alive_bonus* (~fallen).float() - energy_penalty -termination_penalty

    return reward



@dataclass
class RewardCfg:
    '''
    Class to conviniently pack reward function's weights together.
    Change to 0.0 if a component should be ignored in reward.
    '''
    linear_weight: float = 2.0
    angular_weight: float = 1.0
    linear_sigma: float = 0.2
    angular_sigma: float = 0.2
    action_magnitude_weight: float = 0.01
    action_rate_weight: float = 0.1
    terminated_weight: float = 5.0

    def __post_init__(self):
        '''
        Checks if sigmas are positive if we want to include it in reward computation.
        '''

        if (self.linear_weight != 0.0) and (self.linear_sigma <= 0.0):
            raise ValueError("Linear sigma must be positive!")

        if (self.angular_weight != 0.0) and (self.angular_sigma <= 0.0):
            raise ValueError("Angular sigma must be positive!")



def reward(
    lin_vel_b: torch.Tensor,          # (N, 3) linear body velocity
    ang_vel_b: torch.Tensor,          # (N, 3) angular body velocity
    vel_cmd: torch.Tensor,            # (N, 3) [vx, vy, wz] - targetted velocity
    raw_actions: torch.Tensor,        # (N, 14) before clipping to (-1, 1)
    actions: torch.Tensor,            # (N, 14) after clipping to (-1, 1)
    prev_actions: torch.Tensor,       # (N, 14) previously taken action (clipped)
    terminated: torch.Tensor,         # (N,) bool — fall
    params: RewardCfg,                # Desired hyperparameters - weights
    dt: float = 0.02                  # Timestep
    ) -> torch.Tensor:
    '''
    Calculates more refined reward based on robots' positions.
    Impact of particular elements can be controlled by passing desired weights in a RewardCfg object.
    '''


    r = torch.zeros_like(terminated, dtype=torch.float32) #initialse rewards, shape mathing batch size

    '''
    Difference between how we expected our robot to move forward/to the side and how it actually is.
    We reward movement to close to the desired one.
    '''
    if params.linear_weight != 0.0:
        
        lin_err = torch.sum(torch.square(lin_vel_b[:, :2] - vel_cmd[:, :2]), dim=1)

        r = r + params.linear_weight * torch.exp(- lin_err / params.linear_sigma**2)

    '''
    Angular rotation error.
    We reward movements close to desired one.
    '''
    if params.angular_weight != 0.0:
        
        ang_err = torch.square(ang_vel_b[:, 2] - vel_cmd[:, 2])

        r = r + params.angular_weight * torch.exp(- ang_err/ params.angular_sigma**2)

    '''
    Action magnitude - we want nn to not go into extremes.
    We penalise such movements.
    '''
    if params.action_magnitude_weight != 0.0:
        
        act_mag = torch.sum(torch.square(raw_actions), dim=1)
        r = r - params.action_magnitude_weight* act_mag

    '''
    Action rate - we'd like to penalise drastic action changes.
    We penalise such movements.
    '''
    if params.action_rate_weight != 0.0:
        act_rat = torch.sum(torch.square(actions - prev_actions), dim=1)

        r = r - params.action_rate_weight* act_rat

    r = r * dt

    '''Additional penalty for falling down'''
    return r - params.terminated_weight* terminated.float()