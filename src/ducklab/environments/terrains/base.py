from abc import ABC, abstractmethod
from isaaclab.terrains import TerrainImporterCfg

class TerrainBuilder(ABC):

    @abstractmethod
    def build_cfg(self,  *,  prim_path: str,  physics_material) -> TerrainImporterCfg:
        pass
