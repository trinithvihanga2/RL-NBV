import logging
import sys
import types

import numpy as np
import open3d as o3d
import pytest
import torch
from gymnasium import spaces

try:
    import distance.chamfer_distance  # noqa: F401
except (OSError, RuntimeError):
    # CPU-only host fallback when CUDA_HOME / nvcc is unavailable for JIT compilation
    stub_mod = types.ModuleType("distance.chamfer_distance")

    class _PureTorchChamferDistanceFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, xyz1, xyz2):
            dists_sq = torch.cdist(xyz1.float(), xyz2.float()).pow(2)
            dist1 = dists_sq.min(dim=2).values
            dist2 = dists_sq.min(dim=1).values
            return dist1, dist2

        @staticmethod
        def backward(ctx, *grad_outputs):
            raise NotImplementedError("CPU fallback stub only supports forward pass")

    stub_mod.ChamferDistanceFunction = _PureTorchChamferDistanceFunction
    sys.modules["distance.chamfer_distance"] = stub_mod

from envs.rl_nbv_env import PointCloudNextBestViewEnv
from models.pointnet2_cls_ssg import PointNetFeatureExtractionContinuous


def _make_dummy_obs_space(num_points: int = 1024, include_coverage: bool = False) -> spaces.Dict:
    space_dict = {
        "current_point_cloud": spaces.Box(
            low=-1.0, high=1.0, shape=(3, num_points), dtype=np.float32
        ),
        "camera_position": spaces.Box(low=-1.5, high=1.5, shape=(3,), dtype=np.float32),
        "sun_direction": spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
        "fuel_remaining": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        "time_remaining": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        "steps_remaining": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        "visited_directions": spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32),
    }
    if include_coverage:
        space_dict["coverage"] = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    return spaces.Dict(space_dict)


def _make_dummy_batch(batch_size: int = 2, num_points: int = 1024, include_coverage: bool = False) -> dict:
    batch = {
        "current_point_cloud": torch.randn(batch_size, 3, num_points, dtype=torch.float32),
        "camera_position": torch.zeros(batch_size, 3, dtype=torch.float32),
        "sun_direction": torch.tensor([[1.0, 0.0, 0.0]] * batch_size, dtype=torch.float32),
        "fuel_remaining": torch.ones(batch_size, 1, dtype=torch.float32),
        "time_remaining": torch.ones(batch_size, 1, dtype=torch.float32),
        "steps_remaining": torch.ones(batch_size, 1, dtype=torch.float32),
        "visited_directions": torch.full((batch_size, 6), -1.0, dtype=torch.float32),
    }
    if include_coverage:
        batch["coverage"] = torch.zeros(batch_size, 1, dtype=torch.float32)
    return batch


@pytest.fixture
def synthetic_dataset(tmp_path):
    model_dir = tmp_path / "dummy_sat"
    model_dir.mkdir(parents=True, exist_ok=True)
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=12)
    o3d.io.write_triangle_mesh(str(model_dir / "model.obj"), mesh)
    pcd = mesh.sample_points_uniformly(number_of_points=512)
    o3d.io.write_point_cloud(str(model_dir / "model.pcd"), pcd)
    return str(tmp_path)


def test_feature_extractor_scalar_dim():
    assert PointNetFeatureExtractionContinuous.SCALAR_DIM == 15
    obs_space = _make_dummy_obs_space()
    extractor = PointNetFeatureExtractionContinuous(obs_space, features_dim=128)
    assert extractor.scalar_mlp[0].in_features == 15


def test_feature_extractor_forward_without_and_with_extra_coverage_key():
    obs_space = _make_dummy_obs_space()
    extractor = PointNetFeatureExtractionContinuous(obs_space, features_dim=128)
    extractor.eval()

    batch_15 = _make_dummy_batch(batch_size=2, num_points=1024, include_coverage=False)
    with torch.no_grad():
        torch.manual_seed(0)
        out_15 = extractor(batch_15)
    assert out_15.shape == (2, 128)
    assert torch.isfinite(out_15).all()

    # Even if an extra "coverage" key were present, forward() must ignore it cleanly
    batch_with_extra = {k: v.clone() for k, v in batch_15.items()}
    batch_with_extra["coverage"] = torch.ones(2, 1, dtype=torch.float32)
    with torch.no_grad():
        torch.manual_seed(0)
        out_extra = extractor(batch_with_extra)
    assert out_extra.shape == (2, 128)
    assert torch.allclose(out_15, out_extra)


def test_env_observation_space_excludes_coverage_and_preserves_info(synthetic_dataset):
    env = PointCloudNextBestViewEnv(
        data_path=synthetic_dataset,
        observation_space_dim=1024,
        max_step=10,
        fuel_budget=76504.0,
        target_orbit_config={
            "orbit_radius": 1.12,
            "grav_param": 1.0,
            "num_orbits": 2.0,
            "min_transfer_time": 0.2,
            "max_transfer_time": 2.0,
            "unit_scale": 6.25,
        },
        logger=logging.getLogger("test_observation_space"),
    )

    expected_keys = {
        "current_point_cloud",
        "camera_position",
        "sun_direction",
        "fuel_remaining",
        "time_remaining",
        "steps_remaining",
        "visited_directions",
    }
    assert "coverage" not in env.observation_space.spaces
    assert set(env.observation_space.spaces.keys()) == expected_keys

    obs, reset_info = env.reset()
    assert "coverage" not in obs
    assert set(obs.keys()) == expected_keys
    assert env.observation_space.contains(obs)
    assert "current_coverage" in reset_info
    assert 0.0 <= float(reset_info["current_coverage"]) <= 1.0

    action = np.array([0.0, 0.2, -0.5], dtype=np.float32)
    step_obs, reward, terminated, truncated, step_info = env.step(action)
    assert "coverage" not in step_obs
    assert set(step_obs.keys()) == expected_keys
    assert env.observation_space.contains(step_obs)
    assert np.isfinite(reward)
    assert isinstance(terminated, (bool, np.bool_))
    assert isinstance(truncated, (bool, np.bool_))
    assert "current_coverage" in step_info
    assert 0.0 <= float(step_info["current_coverage"]) <= 1.0
