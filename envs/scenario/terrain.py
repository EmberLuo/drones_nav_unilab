"""One shared static map and independently sampled interior tasks."""

import numpy as np
import torch
from scipy.ndimage import label

BOX, BALL, CONE = range(3)
POSTS = 280
BEAMS = 32
COUNTS = (POSTS + BEAMS, 35, 35)
FIELD = 20.0
GRID = 0.2
JITTER = 0.08


def cone_mesh(size):
    import trimesh

    mesh = trimesh.creation.cone(radius=size[0] / 2, height=size[2], sections=48)
    return mesh.apply_translation([0, 0, -size[2] / 2])


def cone_distance(delta, size):
    """Distance to a solid upright cone in its radial cross section."""
    r, h = size[..., 0] / 2, size[..., 2]
    rho = torch.hypot(delta[..., 0], delta[..., 1])
    z = delta[..., 2] + h / 2
    t = (((r - rho) * r + z * h) / (r.square() + h.square())).clamp(0, 1)
    side = torch.hypot(rho - r * (1 - t), z - h * t)
    base = torch.hypot((rho - r).relu(), z)
    inside = (z >= 0) & (rho * h <= r * (h - z))
    return torch.minimum(side, base).masked_fill(inside, 0)


def generate_terrain(seed):
    rng = np.random.default_rng(seed)
    kinds = np.repeat([BOX, BALL, CONE], COUNTS)
    n = len(kinds)
    # Lower corners and widths in 0.1 m pixels. Round shapes use one diameter.
    widths = rng.choice([4, 8], (n, 2))
    widths[kinds != BOX, 1] = widths[kinds != BOX, 0]
    beams = slice(POSTS, POSTS + BEAMS)
    widths[beams] = [4, 4]
    widths[POSTS + np.arange(BEAMS), np.arange(BEAMS) % 2] = rng.choice([24, 32, 40], BEAMS)
    corners = np.empty_like(widths)
    # Place long beams first. Otherwise a fragmented free area can strand them.
    order = rng.permutation(n)
    order = order[np.argsort(-widths[order].prod(axis=1), kind="stable")]
    for count, i in enumerate(order):
        width = widths[i]
        prev = corners[order[:count]]
        upper = prev + widths[order[:count]]
        for _ in range(32):
            # Evaluate candidates together. Each axis contributes only its
            # positive separation, even when the spans overlap on that axis.
            candidates = np.minimum(4 * rng.integers(100, size=(64, 2)), 400 - width)
            start = candidates[:, None, :]
            signed = np.maximum(prev - (start + width), start - upper)
            gap = np.maximum(signed, 0)
            d2 = (gap * gap).sum(axis=-1)
            # Touching footprints form one barrier. No overlaps or slits.
            valid = ((d2 > 100) | (signed.max(axis=-1) == 0)).all(axis=1)
            if valid.any():
                separate = (d2 > 100).all(axis=1)
                corners[i] = candidates[separate.argmax() if separate.any() else valid.argmax()]
                break
        else:
            raise RuntimeError(f"Could not place obstacles for seed {seed}")
    levels = np.array([1, 1.5, 2, 4, 6])
    band = rng.choice(4, n, p=[0.1, 0.15, 0.2, 0.55])
    heights = rng.uniform(levels[band], levels[band + 1]).round(1)
    heights[:POSTS] = 20.0
    heights[beams] = 0.4
    balls = kinds == BALL
    heights[balls] = widths[balls, 0] / 10
    sizes = np.column_stack((widths / 10, heights))
    centers = sizes / 2
    centers[:, :2] += corners / 10 - FIELD
    centers[beams, 2] = rng.uniform(0.9, 3.1, BEAMS)
    centers[balls, 2] = rng.uniform(0.5, 2.5, balls.sum())
    return kinds, centers.astype(np.float32), sizes.astype(np.float32)


def connected_cells(geometry, boundary, margin):
    """Label conservative 3D free cells. Spawn columns must clear all spawn heights."""
    _, centers, sizes = geometry
    axes = [np.arange(boundary[a + "_min"] + GRID / 2, boundary[a + "_max"], GRID) for a in "xy"]
    axes.append(np.arange(0.5, boundary["z_max"] - margin + 0.00001, GRID))
    free = np.ones(tuple(map(len, axes)), bool)
    for c, s in zip(centers, sizes):
        half = s / 2 + margin + GRID / 2 + 1e-5
        region = tuple(
            slice(*np.searchsorted(axis, [v - h, v + h])) for axis, v, h in zip(axes, c, half)
        )
        free[region] = False
    groups, n = label(free)
    if not n or axes[2][-1] < 2.5 - 1e-6:
        raise ValueError("No navigable volume covering spawn heights")
    largest = np.bincount(groups.ravel())[1:].argmax() + 1
    i, j = np.where((groups[:, :, axes[2] <= 2.50001] == largest).all(2))
    cells = np.column_stack((axes[0][i], axes[1][j]))
    return cells[(abs(cells) <= FIELD - 4).all(1)]


def task_pairs(geometry, cells, seed, radius, goal_radius):
    """Precompute blocked pairs once. Store no route or waypoint information."""
    if not len(cells):
        raise ValueError("No interior spawn cells")
    rng = np.random.default_rng(seed)
    _, centers, sizes = geometry
    x, y = centers[:POSTS, :2].T
    # The inscribed disk plus drone radius guarantees contact even with jitter
    # and a straight approach to any point inside the success sphere.
    reach = sizes[:POSTS, :2].min(1) / 2 + radius - np.sqrt(2) * JITTER - 1e-5
    batches = []
    total = 0
    for _ in range(128):
        pairs = cells[rng.integers(len(cells), size=(2048, 2))]
        delta = pairs[:, 1] - pairs[:, 0]
        length2 = (delta**2).sum(1)
        keep = length2 >= (12 + 2 * np.sqrt(2) * JITTER) ** 2
        dx, dy = delta[keep].T[:, :, None]
        a, b = pairs[keep, 0].T[:, :, None]
        t = ((x - a) * dx + (y - b) * dy) / length2[keep, None]
        miss = np.abs((x - a) * dy - (y - b) * dx) / np.sqrt(length2[keep, None])
        blocked = ((t > 0.1) & (t < 0.9) & (miss + t * goal_radius < reach)).any(1)
        batches.append(pairs[keep][blocked])
        total += len(batches[-1])
        if total >= 16384:
            return np.concatenate(batches)[:16384].astype(np.float32)
    raise ValueError("Too few connected pairs with obstructed approaches")


class Terrain:
    def __init__(self, env):
        cfg = env.static_obs_cfg
        seed = cfg["terrain_seed"]
        radius = env.static_collision_drone_radius
        self.geometry = generate_terrain(seed)
        self.device = env.device
        self.goal_radius = env.episode_cfg["at_target_threshold"]
        boundary = env.termination_cfg["world_boundary"]
        cells = connected_cells(self.geometry, boundary, radius + cfg["route_margin"])
        pairs = task_pairs(self.geometry, cells, seed, radius, self.goal_radius)
        self.pairs = torch.as_tensor(pairs, device=self.device)
        _, c, s = self.geometry
        self.centers = torch.as_tensor(c, device=self.device)[None]
        self.sizes = torch.as_tensor(s, device=self.device)[None]

    def select(self, idx):
        pair = self.pairs[torch.randint(len(self.pairs), (len(idx),), device=self.device)]
        rand = torch.rand((len(idx), 2, 3), device=self.device)
        xy = pair + (2 * rand[..., :2] - 1) * JITTER
        return torch.cat((xy, 0.5 + 2 * rand[..., 2:]), -1)

    def distance(self, path):
        # Broadcast the shared geometry. Only evaluate each shape's own kernel.
        boxes, balls, cones = self.centers.split(COUNTS, 1)
        extents, diameters, cone_sizes = self.sizes.split(COUNTS, 1)
        p = path[:, :, None]
        box = ((p - boxes).abs() - extents * 0.5).relu().norm(dim=-1)
        ball = ((p - balls).norm(dim=-1) - diameters[..., 0] * 0.5).relu()
        cone = cone_distance(p - cones, cone_sizes)
        return torch.cat((box, ball, cone), -1)

    def build(self, env):
        import trimesh

        ground, faces = env._build_ground_mesh(env.lidar_ground_half_extent)
        kinds, centers, sizes = self.geometry
        vs, fs = [ground], [faces]
        offset = len(ground)
        for k, c, s in zip(kinds, centers, sizes):
            if k == BOX:
                v, f = env._build_box_mesh(c, s)
            elif k == BALL:
                m = trimesh.creation.icosphere(subdivisions=3, radius=s[0] / 2)
                v, f = m.vertices + c, m.faces
            else:
                m = cone_mesh(s)
                v, f = m.vertices + c, m.faces
            vs.append(v)
            fs.append(f + offset)
            offset += len(v)
        mesh, mesh_ids = env._create_warp_mesh_from_vertices_faces(
            np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.int32)
        )
        env.lidar_wp_mesh = mesh
        return ground, faces, mesh_ids
