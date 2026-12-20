import argparse
import time
from pathlib import Path

from isaaclab.app import AppLauncher


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "microduck_normal_iter_00500.pt"
EPISODE_SECONDS = 15
REPORT_SECONDS = 5


def main():
    parser = argparse.ArgumentParser(description="Play a trained MicroDuck policy.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--surface", choices=("normal", "ice"), default="normal")
    parser.add_argument("--headless", action="store_true", help="Run without visualization.")
    parser.add_argument("--episodes", type=int, default=0, help="Number of episodes, or 0 to run continuously.")
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("--episodes must be non-negative")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    launcher = AppLauncher(visualizer="none" if args.headless else "kit")
    app = launcher.app

    try:
        from src.ducklab.agents.actor_critic import ActorCriticAgent
        from src.ducklab.environments.microduck_factory import MicroduckEnv

        env = MicroduckEnv(
            num_envs=1,
            surface=args.surface,
            episode_len=EPISODE_SECONDS,
        )
        agent = ActorCriticAgent.load(
            args.checkpoint, map_location=env.device
        ).to(env.device)
        agent.eval()

        observations, _ = env.reset()
        episode = 1
        steps = 0
        episode_return = 0.0
        report_step = round(REPORT_SECONDS / env.action_dt)

        while app.is_running():
            frame_start = time.perf_counter()

            actions = agent.act(observations["policy"], deterministic=True)
            observations, rewards, terminated, truncated, info = env.step(actions)

            steps += 1
            episode_return += rewards[0].item()
            elapsed = steps * env.action_dt
            distance = info["pos_x"][0].item()
            fell = terminated[0].item()
            timed_out = truncated[0].item()

            if steps == report_step and not (fell or timed_out):
                print(
                    f"Epizod {episode} po {elapsed:.1f} s | "
                    f"dystans: {distance:+.2f} m | bez upadku",
                    flush=True,
                )

            if fell or timed_out:
                reason = "upadek" if fell else "limit czasu"
                print(
                    f"Epizod {episode} | {reason} | "
                    f"czas: {elapsed:.2f} s | dystans: {distance:+.2f} m | "
                    f"średnia prędkość w osi X: {distance / elapsed:+.2f} m/s | "
                    f"zwrot: {episode_return:.2f}",
                    flush=True,
                )
                if episode == args.episodes:
                    break
                # MicroduckEnv.step() automatycznie resetuje zakończony epizod.
                episode += 1
                steps = 0
                episode_return = 0.0

            if not args.headless:
                x, y = env.robot.data.root_pos_w[0, :2].tolist()
                env.sim.set_camera_view(
                    eye=(x + 0.85, y + 0.85, 0.55),
                    target=(x, y, 0.13),
                )
                env.sim.render()
                time.sleep(max(0.0, env.action_dt - (time.perf_counter() - frame_start)))
    finally:
        app.close()


if __name__ == "__main__":
    main()
