import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .terrains.flat_env import FlatTerrainBuilder

@configclass
class MicroduckSceneCfg(InteractiveSceneCfg):

    terrain = FlatTerrainBuilder().build_cfg(
        prim_path="/World/ground",
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction = 0.8,
                                                        dynamic_friction = 0.6))

    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        spawn=sim_utils.SphereCfg(
            radius=0.1,
            mass_props=sim_utils.MassCfg(mass=0.5),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.12, 0.02)),
        ),
    )
