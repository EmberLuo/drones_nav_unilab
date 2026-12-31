"""Device kernels for angular sampling and range queries on one static mesh."""

import warp as wp


@wp.kernel
def generate_uniform_r2_rays(
    base_index: wp.uint32,
    az_min_rad: float,
    az_span_rad: float,
    el_min_rad: float,
    el_span_rad: float,
    out_dirs: wp.array(dtype=wp.vec3),
):
    beam = wp.tid()
    # Fixed-point R2 sequence. The increments are 2**32 / p and 2**32 / p**2
    # rounded to integers, where the plastic constant p solves p**3 = p + 1.
    # Unsigned wrap gives the fractional parts even at large frame indices.
    n = base_index + wp.uint32(beam)
    x = wp.uint32(2147483648) + n * wp.uint32(3242174889)
    y = wp.uint32(2147483648) + n * wp.uint32(2447445414)
    u = wp.float32(x >> wp.uint32(8)) * (1.0 / 16777216.0)
    v = wp.float32(y >> wp.uint32(8)) * (1.0 / 16777216.0)
    yaw = az_min_rad + az_span_rad * u
    pitch = el_min_rad + el_span_rad * v
    horizontal = wp.cos(pitch)
    out_dirs[beam] = wp.vec3(horizontal * wp.cos(yaw), horizontal * wp.sin(yaw), wp.sin(pitch))


@wp.func
def _range_to_surface(
    mesh: wp.uint64,
    origin: wp.vec3,
    attitude: wp.quat,
    direction: wp.vec3,
    limit: float,
    miss: float,
) -> float:
    world = wp.quat_rotate(wp.normalize(attitude), direction)
    hit = wp.mesh_query_ray(mesh, origin, world, limit)
    if hit.result:
        return hit.t
    return miss


@wp.kernel
def cast_all_rays(
    mesh_ids: wp.array(dtype=wp.uint64),
    positions: wp.array(dtype=wp.vec3),
    quats_xyzw: wp.array(dtype=wp.quat),
    ray_dirs: wp.array(dtype=wp.vec3),
    max_range: float,
    no_hit_value: float,
    out_distances: wp.array2d(dtype=float),
):
    row, beam = wp.tid()
    out_distances[row, beam] = _range_to_surface(
        mesh_ids[0], positions[row], quats_xyzw[row], ray_dirs[beam], max_range, no_hit_value
    )


@wp.kernel
def cast_selected_rays(
    mesh_ids: wp.array(dtype=wp.uint64),
    positions: wp.array(dtype=wp.vec3),
    quats_xyzw: wp.array(dtype=wp.quat),
    ray_dirs: wp.array(dtype=wp.vec3),
    env_ids: wp.array(dtype=wp.int32),
    max_range: float,
    no_hit_value: float,
    out_distances: wp.array2d(dtype=float),
):
    selected, beam = wp.tid()
    row = env_ids[selected]
    out_distances[row, beam] = _range_to_surface(
        mesh_ids[0], positions[row], quats_xyzw[row], ray_dirs[beam], max_range, no_hit_value
    )
