import warp as wp


@wp.kernel
def project_history(
    ranges: wp.array3d(dtype=float),
    directions: wp.array2d(dtype=wp.vec3),
    refs: wp.array2d(dtype=wp.int32),
    rotations: wp.array2d(dtype=wp.mat33),
    offsets: wp.array2d(dtype=wp.vec3),
    threshold: float,
    cap: float,
    nearest: wp.array2d(dtype=float),
    farthest: wp.array2d(dtype=float),
):
    env, slot, ray = wp.tid()
    ref = refs[env, slot]
    if ref < 0:
        return
    depth = ranges[env, slot, ray]
    hit = depth < threshold
    if not hit:
        depth = cap
    point = offsets[env, slot] + (rotations[env, slot] * directions[ref, ray]) * depth
    dist = wp.min(wp.length(point), cap)
    az = wp.atan2(point[1], point[0])
    el = wp.atan2(point[2], wp.max(wp.length(wp.vec2(point[0], point[1])), 1.0e-6))
    a = int(wp.floor((az + wp.pi) / (2.0 * wp.pi) * 80.0)) % 80
    e = wp.clamp(int(wp.floor((el + wp.pi * 0.5) / wp.pi * 40.0)), 0, 39)
    sector = a * 40 + e
    if hit:
        wp.atomic_min(nearest, env, sector, dist)
    else:
        wp.atomic_max(farthest, env, sector, dist)
