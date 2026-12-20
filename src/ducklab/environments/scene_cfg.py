import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg
import os

from .robot import MICRODUCK_CFG
from .terrains.flat_env import FlatTerrainBuilder
from dataclasses import dataclass
from .terrains.base import TerrainBuilder
from .terrains.mountains_env import MountainsTerrainBuilder
from .scene_cfg import MicroduckSceneCfg, ACTIVE_WORLD

# ustalanie parametrów dla 3 zmiennych: wyniosłość terenu (płaski/góry), podłoże(tzn. tarcie - normalne, lód), grawitacja (ziemska, niższa - marsowa):
FLAT_TERRAIN      = FlatTerrainBuilder()
MOUNTAINS_TERRAIN = MountainsTerrainBuilder()

NORMAL_MAT = RigidBodyMaterialBaseCfg(
    static_friction=0.8,
    dynamic_friction=0.6,
)
ICE_MAT = PhysxRigidBodyMaterialCfg(
    static_friction=0.15,
    dynamic_friction=0.1,
    friction_combine_mode="min",
    restitution_combine_mode="min",
)

EARTH_G = (0.0, 0.0, -9.81)
MARS_G  = (0.0, 0.0, -3.72)


@dataclass(frozen=True)
class WorldCfg:
    terrain: TerrainBuilder
    surface: RigidBodyMaterialBaseCfg
    gravity: tuple[float, float, float]

# słownik dostępnych światów (w razie dodawania nowych, łatwo poszerzyć, wystarczy uwzględnić dodatkowe parametry):
WORLDS: dict[str, WorldCfg] = {
    "baseline":      WorldCfg(FLAT_TERRAIN,      NORMAL_MAT, EARTH_G),
    "ice":           WorldCfg(FLAT_TERRAIN,      ICE_MAT,    EARTH_G),
    "mountains":     WorldCfg(MOUNTAINS_TERRAIN, NORMAL_MAT, EARTH_G),
    "low_gravity":   WorldCfg(FLAT_TERRAIN,      NORMAL_MAT, MARS_G),
    "ice_mountains": WorldCfg(MOUNTAINS_TERRAIN, ICE_MAT,    EARTH_G),
    "mars":          WorldCfg(MOUNTAINS_TERRAIN, NORMAL_MAT, MARS_G),
    "icy_mars":      WorldCfg(MOUNTAINS_TERRAIN, ICE_MAT,    MARS_G),
}

ACTIVE_WORLD = WORLDS[os.getenv("WORLD", "baseline")]

#!! wybór świata przy odpalaniu skryptu (np. dla "icy_mars") - niekoniecznie działa(!):
#lokalnie(train): WORLD=icy_mars uv run scripts/train.py
#lokalnie(test): WORLD=icy_mars uv run scripts/evaluate.py
#eden/slurm(smoke): sbatch --export=ALL,WORLD=icy_mars scripts/slurm/smoke.sbatch
##eden/slurm: sbatch --export=ALL,WORLD=icy_mars scripts/slurm/train.sbatch

@configclass
class MicroduckSceneCfg(InteractiveSceneCfg):
    terrain = ACTIVE_WORLD.terrain.build_cfg(
        prim_path="/World/ground",
        physics_material=ACTIVE_WORLD.surface,
    )

    robot = MICRODUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            color=(0.9, 0.9, 0.9),
        ),
    )
