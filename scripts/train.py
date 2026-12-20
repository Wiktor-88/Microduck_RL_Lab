import argparse

from isaaclab.app import AppLauncher

'''Add arguments to be passed in command line.'''
parser = argparse.ArgumentParser()
parser.add_argument("--surface", choices=["normal", "ice"], default="normal")
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--iterations", type=int, default=20)
parser.add_argument("--episode-len", type=int, default=15)
parser.add_argument("--seed", type=int, default=321)

AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

def main() -> None:

    from src.ducklab.agents.actor_critic import ActorCriticAgent
    from src.ducklab.environments.microduck_factory import MicroduckEnv
    from src.ducklab.training.trainer import PPOConfig, PPOTrainer
    from src.ducklab.infrastructure.logger import build_and_save_run_cfg

    env = MicroduckEnv(
        num_envs= args.num_envs,
        surface= args.surface,
        episode_len= args.episode_len)

    model = ActorCriticAgent(
        in_dim= env.obs_dim,
        action_dim= env.action_dim)

    ppo_cfg = PPOConfig(
        seed= args.seed,
        device=str(env.device),
        entropy_coef=0.005,
        clip_value_loss=False,
        checkpoint_dir=f"results/checkpoints/{args.surface}"
    )

    run_cfg = build_and_save_run_cfg(
        run_dir= ppo_cfg.checkpoint_dir,
        env_cfg= env.get_config(),
        ppo_cfg= ppo_cfg,
        cli_args= vars(args)
    )

    trainer = PPOTrainer(
        env= env,
        agent= model,
        config= ppo_cfg
    )

    trainer.train(
        num_iterations=args.iterations,
        log_interval=5)

if __name__ == "__main__":
    try:
        main()
    finally:
        sim_app.close()


