import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR


MICRODUCK_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=(f"{ISAACLAB_NUCLEUS_DIR}/Robots/PollenRobotics/"
                   "MicroDuck/microduck_allcollisions.usd")),

    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.125),
                                               joint_pos={".*": 0.0},
                                               joint_vel={".*": 0.0}),

    actuators={"servos": ImplicitActuatorCfg(joint_names_expr=[".*"],
                                             stiffness=2.0,
                                             damping=0.1,
                                             joint_effort_limit=0.5)})