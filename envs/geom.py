"""Batched unit quaternions in wxyz order."""

import torch


def inv_quat(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def transform_quat_by_quat(v, u):
    a, b = u[..., 1:], v[..., 1:]
    w = u[..., :1] * v[..., :1] - (a * b).sum(-1, keepdim=True)
    return torch.cat((w, u[..., :1] * b + v[..., :1] * a + torch.linalg.cross(a, b)), -1)


def quat_to_R(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


def quat_to_xyz(q, rpy=False, degrees=False):
    w, x, y, z = q.unbind(-1)
    s = 1 if rpy else -1
    angles = torch.stack(
        (
            torch.atan2(2 * (w * x + s * y * z), 1 - 2 * (x * x + y * y)),
            torch.asin((2 * (w * y - s * x * z)).clamp(-1, 1)),
            torch.atan2(2 * (w * z + s * x * y), 1 - 2 * (y * y + z * z)),
        ),
        -1,
    )
    return angles.rad2deg() if degrees else angles


def xyz_to_quat(xyz):
    a, b, c = (xyz / 2).cos().unbind(-1)
    x, y, z = (xyz / 2).sin().unbind(-1)
    return torch.stack(
        (
            a * b * c - x * y * z,
            x * b * c + a * y * z,
            a * y * c - x * b * z,
            a * b * z + x * y * c,
        ),
        -1,
    )
