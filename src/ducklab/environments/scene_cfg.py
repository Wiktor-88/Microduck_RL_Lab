import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg
import os

from .robot import MICRODUCK_CFG
from .terrains.flat_env import FlatTerrainBuilder

SURFACE: dict[str, RigidBodyMaterialBaseCfg] = {
    'normal': RigidBodyMaterialBaseCfg(static_friction=0.8, 
                                        dynamic_friction=0.6),

    'ice': PhysxRigidBodyMaterialCfg(static_friction=0.15, #Much smaller than was before
                                    dynamic_friction=0.1, #As above, should be lower than static
                                    friction_combine_mode='min', #Legs+ ground - strategy of combining those frictions on contact
                                    restitution_combine_mode='min')
}




@configclass
class MicroduckSceneCfg(InteractiveSceneCfg):

    terrain = FlatTerrainBuilder().build_cfg(
        prim_path="/World/ground",
        physics_material=SURFACE[os.getenv("SURFACE", "normal")])

    robot = MICRODUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sky_light = AssetBaseCfg(prim_path="/World/skyLight",
                             spawn=sim_utils.DomeLightCfg(intensity=750.0,
                                                          color=(0.9, 0.9, 0.9)))