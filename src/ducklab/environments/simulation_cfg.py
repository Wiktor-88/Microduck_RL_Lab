from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg


SIMULATION_CFG = SimulationCfg(
    dt=1.0 / 120.0,
    gravity=(0.0, 0.0, -9.81),
    physics=PhysxCfg(),
)