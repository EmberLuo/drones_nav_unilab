from point_rl.spec import CONTROL_MODE


def validate_mode(ckpt, env_cfg):
    """Require an explicit control interface on both sides of the checkpoint."""
    if ckpt.get("control_mode") != CONTROL_MODE or env_cfg.get("control_mode") != CONTROL_MODE:
        raise ValueError(
            "Incompatible checkpoint control mode: expected 'velocity' in both checkpoint and config.yaml."
        )
