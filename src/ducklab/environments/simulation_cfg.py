from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg
from .scene_cfg import ACTIVE_WORLD


SIMULATION_CFG = SimulationCfg(
    dt=1.0 / 120.0,
    gravity=ACTIVE_WORLD.gravity,
    physics=PhysxCfg(),
)
