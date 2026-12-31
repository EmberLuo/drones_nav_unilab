"""Velocity and heading servo. No navigation or obstacle information is used."""

import torch

from envs.geom import quat_to_R


def track_velocity(action, velocity, quat, local_to_world):
    """Track a normalized XYZ command in a fixed, level episode frame."""
    local_velocity = (local_to_world.mT @ velocity.unsqueeze(-1)).squeeze(-1)
    acc = ((action * 4.0 - local_velocity) * 4.5).clamp(-6.0, 6.0)
    acc[:, 2] += 9.81
    body_to_local = local_to_world.mT @ quat_to_R(quat)
    body = (body_to_local.mT @ acc.unsqueeze(-1)).squeeze(-1)
    direction = torch.nn.functional.normalize(body, dim=1)
    heading = torch.atan2(body_to_local[:, 1, 0], body_to_local[:, 0, 0])
    yaw_rate = (-3.0 * heading).clamp(-1, 1)
    return torch.stack(
        (body[:, 2] / 19.62, -12 * direction[:, 1], 12 * direction[:, 0], yaw_rate),
        dim=1,
    )
