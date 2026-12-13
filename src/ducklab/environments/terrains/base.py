from abc import ABC, abstractmethod
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg, RigidBodyMaterialFragment

class TerrainBuilder(ABC):

    @abstractmethod
    def build_cfg(self,  *,  prim_path: str,  
                  physics_material: RigidBodyMaterialBaseCfg | RigidBodyMaterialFragment | list[RigidBodyMaterialFragment]) -> TerrainImporterCfg:
        pass
