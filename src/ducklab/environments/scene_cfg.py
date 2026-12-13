import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg

from .robot import MICRODUCK_CFG
from .terrains.flat_env import FlatTerrainBuilder

@configclass
class MicroduckSceneCfg(InteractiveSceneCfg):

    terrain = FlatTerrainBuilder().build_cfg(
        prim_path="/World/ground",
        physics_material=RigidBodyMaterialBaseCfg(static_friction=0.8,
                                                  dynamic_friction=0.6))

    robot = MICRODUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sky_light = AssetBaseCfg(prim_path="/World/skyLight",
                             spawn=sim_utils.DomeLightCfg(intensity=750.0,
                                                          color=(0.9, 0.9, 0.9)))