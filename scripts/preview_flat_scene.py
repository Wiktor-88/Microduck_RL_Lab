from isaaclab.app import AppLauncher

app_launcher = AppLauncher(visualizer="kit", headless=False)
simulation_app = app_launcher.app

try:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext

    from src.ducklab.environments.scene_cfg import MicroduckSceneCfg

    sim = SimulationContext(SimulationCfg())
    scene = InteractiveScene(MicroduckSceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()
    sim.set_camera_view(eye=(2.0, 2.0, 1.4), target=(0.0, 0.0, 0.45))

    if not sim.stage.GetPrimAtPath("/World/ground").IsValid():
        raise RuntimeError("Ground missing at /World/ground")

    print("OK: ground exists at /World/ground")

    while simulation_app.is_running():
        sim.step()
finally:
    simulation_app.close()
