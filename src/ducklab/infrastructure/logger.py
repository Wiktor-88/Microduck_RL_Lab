import subprocess
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _git_info() -> dict[str, Any]:
    """Get information about code version of experiment run."""

    try:
        #Get commit ID
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True
        ).strip()

        #Check id there are any unpublished changes
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text= True
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}

    #If git is not installed
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}

def build_and_save_run_cfg(
        run_dir: str | Path,
        env_cfg: dict[str, Any],
        ppo_cfg: Any,
        cli_args: dict[str, Any]
) -> dict[str, Any]:
    '''
    Get and save all possible parameters used in a run.
    '''

    raw_info = {
        "Time": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "cli": cli_args,
        "PPO": asdict(ppo_cfg),
        **env_cfg
    }

    clean_info = json.loads(json.dumps(raw_info, default=str))

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "run_config.json").write_text(
        json.dumps(clean_info, indent=2), encoding="utf-8"
    )

    return clean_info