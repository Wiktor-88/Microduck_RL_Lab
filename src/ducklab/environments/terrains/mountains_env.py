from .base import TerrainBuilder
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
from isaaclab.terrains.height_field import HfWaveTerrainCfg


class MountainsTerrainBuilder(TerrainBuilder):
    def build_cfg(
        self,
        *,
        prim_path: str,
        physics_material: ...,
        amplitude_range: tuple[float, float] = (0.04, 0.12),
        num_waves: int = 4,
    ) -> TerrainImporterCfg:
        return TerrainImporterCfg(
            collision_group=-1,
            prim_path=prim_path,
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=(8.0, 8.0),
                num_rows=10,
                num_cols=10,
                horizontal_scale=0.1,
                vertical_scale=0.005,
                curriculum=False,
                sub_terrains={
                    "waves": HfWaveTerrainCfg(
                        proportion=1.0,
                        amplitude_range=amplitude_range,
                        num_waves=num_waves,
                    )
                },
            ),
            physics_material=physics_material,
        )
