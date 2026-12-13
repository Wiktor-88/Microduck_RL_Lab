from isaaclab.app import AppLauncher

app_launcher = AppLauncher(visualizer="kit", headless=False)
simulation_app = app_launcher.app

try:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from src.ducklab.environments.scene_cfg import MicroduckSceneCfg

    from src.ducklab.environments.simulation_cfg import SIMULATION_CFG

    sim = SimulationContext(SIMULATION_CFG)

    scene = InteractiveScene(MicroduckSceneCfg(num_envs=4, env_spacing=2.5))

    sim.reset()

    sim.set_camera_view(eye=(0.8, 0.8, 0.6), target=(0.0, 0.0, 0.15))

    robot = scene["robot"]

    print("Microduck initialized")
    print("Number of joints:", robot.num_joints)
    print("Joint names:", robot.joint_names)

    sim_dt = sim.get_physics_dt()

    while simulation_app.is_running():
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        print("Scene entities:", scene.keys())
        print("Number of environments:", scene.cfg.num_envs)

finally:
    simulation_app.close()