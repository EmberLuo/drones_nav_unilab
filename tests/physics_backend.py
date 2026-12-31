"""Backend selection must fail early and suggest a working installation command."""

from unittest.mock import patch

from envs.physics import Quadrotor

with patch("envs.physics.find_spec", return_value=None):
    try:
        Quadrotor(1, 0.002, "cpu", backend="mjwarp")
    except ValueError as error:
        assert "CUDA" in str(error)
    else:
        raise AssertionError("Accepted MJWarp on CPU")
    try:
        Quadrotor(1, 0.002, "cuda:0", backend="mjwarp")
    except ImportError as error:
        assert "requirements-mjwarp.txt" in str(error)
    else:
        raise AssertionError("Missing MJWarp dependency was not diagnosed")
print("Physics backend guards passed")
