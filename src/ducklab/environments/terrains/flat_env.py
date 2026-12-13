from .base import TerrainBuilder
from isaaclab.terrains import TerrainImporterCfg


class FlatTerrainBuilder(TerrainBuilder):
    """
    Very basic class defining the flat environment that the microduck will walk on
    """

    def build_cfg(
            self,
            *,
            prim_path: str,
            physics_material: ...
            ) -> TerrainImporterCfg:
        """
        All args are must call (besides terrain_type and collision_group):

            - prim_path -> a string of USD scene path for terrain,
            for example "/World/ground"

            - physics_material -> Material that the robot will touch,
            it also defines some propteries like friction

        Returns:
            A TerrainImporterCfg with terrain_type="plane" and collision_group=-1,
            allowing robots in every environment to collide with the ground during 
            training many robots at once in same environments
        """

        return TerrainImporterCfg(
            collision_group = -1,
            prim_path = prim_path,
            terrain_type = 'plane',
            physics_material = physics_material
            )


