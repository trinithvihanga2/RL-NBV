import argparse
import copy
import gc
import logging
import os
import sys
import types

import gymnasium as gym
import numpy as np
import pytest
import stable_baselines3
import torch
import torch.nn as nn
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.vec_env import DummyVecEnv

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

import train
from custom_callback import NextBestViewCustomCallback
from models.pointnet2_cls_ssg import PointNetFeatureExtractionContinuous

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(REPO_ROOT, "config.yaml")
PRETRAINED_PATH = os.path.join(
    REPO_ROOT, "models", "pretrained", "pointnet2_ssg_wo_normals", "checkpoints", "best_model.pth"
)


def _make_obs_space(num_points: int = 1024) -> spaces.Dict:
    return spaces.Dict(
        {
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
    )


class _DummyNBVEnv(gym.Env):
    """Lightweight 15-scalar C_t-free Dict-obs environment for fast CPU PPO-LSTM tests."""

    def __init__(
        self,
        num_points: int = 1024,
        episode_lengths: tuple[int, ...] = (3, 5),
        model_num: int = 2,
        terminated_coverage: float = 0.97,
        seed: int = 0,
    ):
        super().__init__()
        self.num_points = num_points
        self.observation_space = _make_obs_space(num_points=num_points)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self._episode_lengths = episode_lengths
        self._ep_idx = 0
        self._step_cnt = 0
        self._rng = np.random.default_rng(seed)
        self.terminated_coverage = terminated_coverage
        self.current_coverage = 0.25
        self.shapenet_reader = types.SimpleNamespace(model_num=model_num)

    def _make_obs(self, step_idx: int) -> dict[str, np.ndarray]:
        pc = self._rng.uniform(-0.5, 0.5, size=(3, self.num_points)).astype(np.float32)
        angle = float(step_idx) * 0.4
        cam = np.array([np.cos(angle), np.sin(angle), 0.1], dtype=np.float32)
        sun = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        frac = float(max(0.0, 1.0 - step_idx / 10.0))
        return {
            "current_point_cloud": pc,
            "camera_position": cam,
            "sun_direction": sun,
            "fuel_remaining": np.array([frac], dtype=np.float32),
            "time_remaining": np.array([frac], dtype=np.float32),
            "steps_remaining": np.array([frac], dtype=np.float32),
            "visited_directions": np.linspace(-1.0, 1.0, 6, dtype=np.float32),
        }

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_cnt = 0
        self._cur_ep_len = self._episode_lengths[self._ep_idx % len(self._episode_lengths)]
        self._ep_idx += 1
        self.current_coverage = 0.25
        return self._make_obs(0), {"current_coverage": self.current_coverage}

    def step(self, action):
        self._step_cnt += 1
        action = np.asarray(action, dtype=np.float32)
        reward = float(0.1 - 0.05 * np.linalg.norm(action))
        self.current_coverage = min(1.0, 0.25 + 0.2 * self._step_cnt)
        terminated = self._step_cnt >= self._cur_ep_len
        truncated = False
        obs = self._make_obs(self._step_cnt)
        return obs, reward, terminated, truncated, {"current_coverage": self.current_coverage}


def _load_default_args() -> argparse.Namespace:
    cfg = train.load_config(CONFIG_PATH)
    return argparse.Namespace(**train.config_to_args(cfg))


def test_config_and_policy_kwargs_lstm_and_fallback():
    args = _load_default_args()
    assert args.ppo_use_lstm is True
    assert args.ppo_lstm_hidden_size == 256
    assert args.ppo_n_lstm_layers == 1
    assert args.ppo_shared_lstm is False
    assert args.ppo_enable_critic_lstm is True
    assert args.ppo_total_steps == 1500000
    assert args.ppo_n_steps == 2048
    assert args.ppo_batch_size == 128
    assert args.ppo_n_epochs == 10
    assert args.env_num == 8
    assert (args.ppo_n_steps * args.env_num) % args.ppo_batch_size == 0

    assert train.get_ppo_class(True) is RecurrentPPO
    assert train.get_ppo_class(False) is stable_baselines3.PPO

    lstm_kwargs = train.build_policy_kwargs(args)
    assert lstm_kwargs["features_extractor_class"] is PointNetFeatureExtractionContinuous
    assert lstm_kwargs["features_extractor_kwargs"] == {"features_dim": 128}
    assert lstm_kwargs["share_features_extractor"] is True
    assert lstm_kwargs["lstm_hidden_size"] == 256
    assert lstm_kwargs["n_lstm_layers"] == 1
    assert lstm_kwargs["shared_lstm"] is False
    assert lstm_kwargs["enable_critic_lstm"] is True

    # Invalid combo: shared_lstm and enable_critic_lstm cannot both be True
    bad_args = argparse.Namespace(**vars(args))
    bad_args.ppo_shared_lstm = True
    bad_args.ppo_enable_critic_lstm = True
    with pytest.raises(ValueError, match="shared_lstm"):
        train.build_policy_kwargs(bad_args)

    # Feedforward PPO fallback omits LSTM kwargs
    ff_args = argparse.Namespace(**vars(args))
    ff_args.ppo_use_lstm = False
    ff_kwargs = train.build_policy_kwargs(ff_args)
    assert "lstm_hidden_size" not in ff_kwargs
    assert ff_kwargs["features_extractor_class"] is PointNetFeatureExtractionContinuous


def test_recurrent_ppo_instantiation_and_parameter_counts():
    args = _load_default_args()
    policy_kwargs = train.build_policy_kwargs(args)
    env = _DummyNBVEnv(num_points=1024)

    assert "coverage" not in env.observation_space.spaces
    assert PointNetFeatureExtractionContinuous.SCALAR_DIM == 15

    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        learning_rate=train.linear_schedule(args.ppo_learning_rate),
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )

    assert isinstance(model.policy, RecurrentMultiInputActorCriticPolicy)
    assert isinstance(model.policy.features_extractor, PointNetFeatureExtractionContinuous)
    assert model.policy.share_features_extractor is True
    assert model.policy.pi_features_extractor is model.policy.features_extractor
    assert model.policy.vf_features_extractor is model.policy.features_extractor

    assert model.policy.lstm_actor.input_size == 128
    assert model.policy.lstm_actor.hidden_size == 256
    assert model.policy.lstm_actor.num_layers == 1
    assert model.policy.lstm_critic is not None
    assert model.policy.lstm_critic.input_size == 128
    assert model.policy.lstm_critic.hidden_size == 256
    assert model.policy.lstm_critic.num_layers == 1

    total_params = sum(p.numel() for p in model.policy.parameters())
    opt_params = sum(
        p.numel() for g in model.policy.optimizer.param_groups for p in g["params"]
    )
    assert total_params == 2_475_463
    assert opt_params == total_params

    # Feedforward PPO fallback still instantiates cleanly
    ff_args = argparse.Namespace(**vars(args))
    ff_args.ppo_use_lstm = False
    ff_model = train.get_ppo_class(False)(
        policy="MultiInputPolicy",
        env=env,
        policy_kwargs=train.build_policy_kwargs(ff_args),
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )
    assert isinstance(ff_model, stable_baselines3.PPO)
    assert sum(p.numel() for p in ff_model.policy.parameters()) == 1_619_399


def test_pretrained_pointnet_transfer_into_multi_input_lstm_policy():
    assert os.path.exists(PRETRAINED_PATH), f"Missing pretrained weights: {PRETRAINED_PATH}"

    args = _load_default_args()
    args.pretrained_model_path = PRETRAINED_PATH
    policy_kwargs = train.build_policy_kwargs(args)
    env = _DummyNBVEnv(num_points=1024)

    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )

    logger = logging.getLogger("test_ppo_lstm_pretrained")
    train.transfer_pretrained_weights(model, args, logger)

    checkpoint = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=False)
    pretrained_dict = checkpoint["model_state_dict"]
    expected_keys = [
        k for k in sorted(pretrained_dict.keys()) if k not in ("fc3.bias", "fc3.weight")
    ]
    assert len(expected_keys) == 77

    fe_sd = model.policy.features_extractor.state_dict()
    pi_fe_sd = model.policy.pi_features_extractor.state_dict()
    vf_fe_sd = model.policy.vf_features_extractor.state_dict()

    for key in expected_keys:
        target = pretrained_dict[key].cpu()
        assert torch.allclose(fe_sd[key].cpu(), target, atol=0.0, rtol=0.0), (
            f"features_extractor.{key} did not retain pretrained weights"
        )
        assert torch.allclose(pi_fe_sd[key].cpu(), target, atol=0.0, rtol=0.0), (
            f"pi_features_extractor.{key} did not retain pretrained weights"
        )
        assert torch.allclose(vf_fe_sd[key].cpu(), target, atol=0.0, rtol=0.0), (
            f"vf_features_extractor.{key} did not retain pretrained weights"
        )

    # Freezing sa1/sa2/sa3 leaves LSTM weights trainable
    train.freeze_feature_extractor(model, logger)
    assert all(not p.requires_grad for p in model.policy.features_extractor.sa1.parameters())
    assert all(not p.requires_grad for p in model.policy.features_extractor.sa2.parameters())
    assert all(not p.requires_grad for p in model.policy.features_extractor.sa3.parameters())
    assert all(p.requires_grad for p in model.policy.lstm_actor.parameters())
    assert all(p.requires_grad for p in model.policy.lstm_critic.parameters())


def test_recurrent_predict_state_progression_and_episode_start_reset():
    args = _load_default_args()
    policy_kwargs = train.build_policy_kwargs(args)
    env = _DummyNBVEnv(num_points=1024, seed=123)

    torch.manual_seed(0)
    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )

    obs, _ = env.reset(seed=42)

    # Step 0: fresh episode start with state=None
    torch.manual_seed(7)
    action_0, state_1 = model.predict(
        obs,
        state=None,
        episode_start=np.ones((1,), dtype=bool),
        deterministic=True,
    )
    assert action_0.shape == (3,)
    assert np.isfinite(action_0).all()
    assert isinstance(state_1, tuple) and len(state_1) == 2
    assert state_1[0].shape == (1, 1, 256)
    assert state_1[1].shape == (1, 1, 256)
    assert np.isfinite(state_1[0]).all() and np.isfinite(state_1[1]).all()
    assert not np.allclose(state_1[0], 0.0)

    # Step 1: carry state_1 forward with episode_start=False on the same obs
    torch.manual_seed(7)
    action_1, state_2 = model.predict(
        obs,
        state=state_1,
        episode_start=np.zeros((1,), dtype=bool),
        deterministic=True,
    )
    assert np.isfinite(action_1).all()
    assert not np.allclose(state_2[0], state_1[0]), "LSTM hidden state must advance"
    assert not np.allclose(state_2[1], state_1[1]), "LSTM cell state must advance"
    assert not np.allclose(action_1, action_0), "Policy output should depend on LSTM state"

    # Reset via episode_start=True while passing non-zero state_2 -> must match step 0 exactly
    torch.manual_seed(7)
    action_reset, state_reset = model.predict(
        obs,
        state=state_2,
        episode_start=np.ones((1,), dtype=bool),
        deterministic=True,
    )
    assert np.allclose(action_reset, action_0, atol=1e-6)
    assert np.allclose(state_reset[0], state_1[0], atol=1e-6)
    assert np.allclose(state_reset[1], state_1[1], atol=1e-6)


def test_micro_learn_update_and_save_load_roundtrip(tmp_path):
    args = _load_default_args()
    policy_kwargs = train.build_policy_kwargs(args)

    # Two parallel envs with staggered episode lengths (2 and 3) to exercise
    # RecurrentDictRolloutBuffer sequence chunking and zero-padding while
    # keeping CPU memory/runtime modest for unit tests.
    vec_env = DummyVecEnv(
        [
            lambda: _DummyNBVEnv(num_points=1024, episode_lengths=(2, 3), seed=10),
            lambda: _DummyNBVEnv(num_points=1024, episode_lengths=(3, 2), seed=20),
        ]
    )

    torch.manual_seed(1)
    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=vec_env,
        policy_kwargs=policy_kwargs,
        learning_rate=train.linear_schedule(args.ppo_learning_rate),
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=args.ppo_gamma,
        gae_lambda=args.ppo_gae_lambda,
        clip_range=args.ppo_clip_range,
        ent_coef=args.ppo_ent_coef,
        vf_coef=args.ppo_vf_coef,
        max_grad_norm=args.ppo_max_grad_norm,
        device="cpu",
        verbose=0,
    )

    actor_lstm_before = [p.detach().clone() for p in model.policy.lstm_actor.parameters()]
    critic_lstm_before = [p.detach().clone() for p in model.policy.lstm_critic.parameters()]

    gc.collect()
    model.learn(total_timesteps=8, log_interval=100)

    assert model.num_timesteps == 8
    assert model._n_updates == 1
    assert "train/loss" in model.logger.name_to_value
    assert np.isfinite(model.logger.name_to_value["train/loss"])
    assert np.isfinite(model.logger.name_to_value["train/policy_gradient_loss"])
    assert np.isfinite(model.logger.name_to_value["train/value_loss"])

    # All policy parameters must remain finite
    for name, param in model.policy.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite parameter after learn: {name}"

    # Both actor and critic LSTM weights must have been updated by PPO-LSTM backprop
    actor_changed = any(
        not torch.allclose(b, a.detach())
        for b, a in zip(actor_lstm_before, model.policy.lstm_actor.parameters())
    )
    critic_changed = any(
        not torch.allclose(b, a.detach())
        for b, a in zip(critic_lstm_before, model.policy.lstm_critic.parameters())
    )
    assert actor_changed, "lstm_actor weights did not update during model.learn()"
    assert critic_changed, "lstm_critic weights did not update during model.learn()"

    # Save and reload via train.load_checkpoint(..., use_lstm=True)
    ckpt_base = str(tmp_path / "ppo_lstm_smoke")
    logger = logging.getLogger("test_ppo_lstm_roundtrip")
    train.save_checkpoint(model, ckpt_base, logger, timestep=model.num_timesteps)
    assert os.path.exists(ckpt_base + ".zip")

    eval_env = _DummyNBVEnv(num_points=1024, seed=99)
    obs_seq = [eval_env.reset(seed=99)[0], eval_env._make_obs(1), eval_env._make_obs(2)]

    # Roll out 3 deterministic steps before reload
    states_before = None
    ep_start = np.ones((1,), dtype=bool)
    actions_before = []
    for i, ob in enumerate(obs_seq):
        torch.manual_seed(100 + i)
        act, states_before = model.predict(
            ob, state=states_before, episode_start=ep_start, deterministic=True
        )
        actions_before.append(act)
        ep_start = np.zeros((1,), dtype=bool)

    reloaded = train.load_checkpoint(
        ckpt_base, vec_env, policy_kwargs, logger, use_lstm=True, device="cpu"
    )
    assert isinstance(reloaded, RecurrentPPO)
    assert isinstance(reloaded.policy, RecurrentMultiInputActorCriticPolicy)
    assert reloaded.policy.lstm_actor.hidden_size == 256
    assert reloaded.policy.lstm_actor.num_layers == 1

    # Roll out identical 3 deterministic steps after reload
    states_after = None
    ep_start = np.ones((1,), dtype=bool)
    actions_after = []
    for i, ob in enumerate(obs_seq):
        torch.manual_seed(100 + i)
        act, states_after = reloaded.predict(
            ob, state=states_after, episode_start=ep_start, deterministic=True
        )
        actions_after.append(act)
        ep_start = np.zeros((1,), dtype=bool)

    for a0, a1 in zip(actions_before, actions_after):
        assert np.allclose(a0, a1, atol=1e-6)
    assert np.allclose(states_before[0], states_after[0], atol=1e-6)
    assert np.allclose(states_before[1], states_after[1], atol=1e-6)


def test_eval_functions_thread_and_reset_lstm_states(tmp_path):
    """Verify both train.caculate_average_coverage and NextBestViewCustomCallback
    properly initialize, thread, and reset (lstm_states, episode_starts) per episode.
    """
    args = _load_default_args()
    policy_kwargs = train.build_policy_kwargs(args)
    eval_env = _DummyNBVEnv(num_points=1024, episode_lengths=(3, 3), model_num=2, seed=5)

    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=eval_env,
        policy_kwargs=policy_kwargs,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )

    predict_calls = []
    orig_predict = model.predict

    def spy_predict(observation, state=None, episode_start=None, deterministic=False):
        predict_calls.append(
            {
                "state_is_none": state is None,
                "episode_start": None if episode_start is None else np.array(episode_start, copy=True),
                "deterministic": deterministic,
            }
        )
        return orig_predict(
            observation,
            state=state,
            episode_start=episode_start,
            deterministic=deterministic,
        )

    model.predict = spy_predict

    # 1) Test train.caculate_average_coverage
    out_file = str(tmp_path / "train_eval.txt")
    logger = logging.getLogger("test_ppo_lstm_eval")
    avg_cov = train.caculate_average_coverage(eval_env, model, step_size=4, output_file=out_file, logger=logger)
    assert avg_cov.shape == (4,)
    assert np.isfinite(avg_cov).all()
    assert len(predict_calls) == 6  # 2 models * 3 steps

    for ep_start_idx in (0, 3):
        assert predict_calls[ep_start_idx]["state_is_none"] is True
        assert np.array_equal(predict_calls[ep_start_idx]["episode_start"], np.array([True]))
        assert predict_calls[ep_start_idx]["deterministic"] is True
        for offset in (1, 2):
            assert predict_calls[ep_start_idx + offset]["state_is_none"] is False
            assert np.array_equal(
                predict_calls[ep_start_idx + offset]["episode_start"], np.array([False])
            )

    # 2) Test NextBestViewCustomCallback._caculate_average_coverage
    predict_calls.clear()
    cb_out_file = str(tmp_path / "cb_eval.txt")
    cb = NextBestViewCustomCallback(
        output_file=cb_out_file,
        verify_env=eval_env,
        test_env=eval_env,
        check_freq=100,
        step_size=4,
        best_model_path=str(tmp_path / "best_model_coverage"),
        save_freq=100,
        save_path=str(tmp_path / "ckpts"),
        verbose=0,
    )
    cb.model = model
    final_cov = cb._caculate_average_coverage()
    assert np.isfinite(final_cov)
    assert len(predict_calls) == 6  # 2 models * 3 steps

    for ep_start_idx in (0, 3):
        assert predict_calls[ep_start_idx]["state_is_none"] is True
        assert np.array_equal(predict_calls[ep_start_idx]["episode_start"], np.array([True]))
        assert predict_calls[ep_start_idx]["deterministic"] is True
        for offset in (1, 2):
            assert predict_calls[ep_start_idx + offset]["state_is_none"] is False
            assert np.array_equal(
                predict_calls[ep_start_idx + offset]["episode_start"], np.array([False])
            )


def _make_valid_obs_batch(
    n_rows: int, num_points: int = 1024, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Create realistic non-zero observation tensors matching real env invariants."""
    gen = torch.Generator().manual_seed(seed)
    pc = torch.rand((n_rows, 3, num_points), generator=gen, dtype=torch.float32) - 0.5
    cam = torch.randn((n_rows, 3), generator=gen, dtype=torch.float32)
    cam = cam / cam.norm(dim=1, keepdim=True).clamp(min=1e-6) * 1.12
    sun = torch.randn((n_rows, 3), generator=gen, dtype=torch.float32)
    sun = sun / sun.norm(dim=1, keepdim=True).clamp(min=1e-6)
    fuel = torch.rand((n_rows, 1), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    time_ = torch.rand((n_rows, 1), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    steps_ = torch.rand((n_rows, 1), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    visited = torch.rand((n_rows, 6), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    return {
        "current_point_cloud": pc,
        "camera_position": cam,
        "sun_direction": sun,
        "fuel_remaining": fuel,
        "time_remaining": time_,
        "steps_remaining": steps_,
        "visited_directions": visited,
    }


def _make_padded_sequence_batch(
    seq_lengths: list[int],
    max_length: int,
    num_points: int = 1024,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build a RecurrentDictRolloutBuffer-style right zero-padded minibatch."""
    n_seq = len(seq_lengths)
    padded_b = n_seq * max_length
    n_valid = sum(seq_lengths)
    unpadded_obs = _make_valid_obs_batch(n_valid, num_points=num_points, seed=seed)

    valid_mask = torch.zeros(padded_b, dtype=torch.bool)
    for seq_idx, length in enumerate(seq_lengths):
        assert 0 <= length <= max_length
        start = seq_idx * max_length
        valid_mask[start : start + length] = True
    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)

    padded_obs: dict[str, torch.Tensor] = {}
    for key, val in unpadded_obs.items():
        buf = torch.zeros((padded_b,) + val.shape[1:], dtype=val.dtype)
        buf[valid_idx] = val
        padded_obs[key] = buf

    return padded_obs, unpadded_obs, valid_mask, valid_idx


def _attach_sa_batch_hooks(
    extractor: PointNetFeatureExtractionContinuous,
) -> tuple[list[int], list[int], list]:
    """Record batch sizes passed into sa1 and sa2 via forward pre-hooks."""
    sa1_batches: list[int] = []
    sa2_batches: list[int] = []
    h1 = extractor.sa1.register_forward_pre_hook(
        lambda _mod, inputs: sa1_batches.append(int(inputs[0].shape[0]))
    )
    h2 = extractor.sa2.register_forward_pre_hook(
        lambda _mod, inputs: sa2_batches.append(int(inputs[0].shape[0]))
    )
    return sa1_batches, sa2_batches, [h1, h2]


def _snapshot_bn_stats(
    module: nn.Module,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Snapshot running stats of all BatchNorm1d/BatchNorm2d submodules."""
    stats = {}
    for name, sub in module.named_modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d)):
            stats[name] = (
                sub.running_mean.detach().clone(),
                sub.running_var.detach().clone(),
                sub.num_batches_tracked.detach().clone(),
            )
    return stats


def test_padded_sequence_batch_500_rows_skips_padding_and_matches_unpadded():
    """10 sequences x 50 steps = 500 rows (128 valid + 372 zero-padded):
    - sa1/sa2 forward hooks prove PointNet++ receives ONLY 128 rows (never 500).
    - Valid outputs match direct 128-row unpadded forward in BOTH eval() and train() modes.
    - BatchNorm running stats in train() mode are identical (zero padding pollution).
    """
    seq_lengths = [50, 20, 15, 10, 9, 8, 6, 4, 4, 2]
    assert len(seq_lengths) == 10 and sum(seq_lengths) == 128
    padded_obs, unpadded_obs, valid_mask, valid_idx = _make_padded_sequence_batch(
        seq_lengths=seq_lengths, max_length=50, num_points=1024, seed=11
    )
    assert padded_obs["current_point_cloud"].shape == (500, 3, 1024)
    assert int(valid_mask.sum().item()) == 128

    obs_space = _make_obs_space(num_points=1024)
    torch.manual_seed(0)
    ext_eval = PointNetFeatureExtractionContinuous(obs_space, features_dim=128)
    ext_eval.eval()

    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext_eval)
    try:
        with torch.no_grad():
            torch.manual_seed(123)
            out_padded_eval = ext_eval(padded_obs)
            assert sa1_b == [128], f"sa1 should receive 128 valid rows, got {sa1_b}"
            assert sa2_b == [128], f"sa2 should receive 128 valid rows, got {sa2_b}"

            sa1_b.clear()
            sa2_b.clear()
            torch.manual_seed(123)
            out_unpadded_eval = ext_eval(unpadded_obs)
            assert sa1_b == [128]
            assert sa2_b == [128]
    finally:
        for h in hooks:
            h.remove()

    assert out_padded_eval.shape == (500, 128)
    assert torch.isfinite(out_padded_eval).all()
    assert torch.allclose(out_padded_eval[valid_idx], out_unpadded_eval, atol=1e-5)
    assert torch.equal(
        out_padded_eval[~valid_mask], torch.zeros((372, 128), dtype=out_padded_eval.dtype)
    )

    # Train mode comparison (no_grad keeps CPU RSS modest while still running full
    # BatchNorm training=True batch normalization and running-stat updates).
    torch.manual_seed(1)
    ext_train_padded = PointNetFeatureExtractionContinuous(obs_space, features_dim=128)
    ext_train_unpadded = copy.deepcopy(ext_train_padded)
    ext_train_padded.train()
    ext_train_unpadded.train()

    bn_before = _snapshot_bn_stats(ext_train_padded)
    assert len(bn_before) == 11  # 3x3 SA BatchNorm2d + bn1 + bn2

    sa1_t, sa2_t, hooks_t = _attach_sa_batch_hooks(ext_train_padded)
    try:
        with torch.no_grad():
            torch.manual_seed(456)
            out_padded_train = ext_train_padded(padded_obs)
            assert sa1_t == [128]
            assert sa2_t == [128]

            torch.manual_seed(456)
            out_unpadded_train = ext_train_unpadded(unpadded_obs)
    finally:
        for h in hooks_t:
            h.remove()

    assert out_padded_train.shape == (500, 128)
    assert torch.allclose(out_padded_train[valid_idx], out_unpadded_train, atol=1e-5)
    assert torch.equal(
        out_padded_train[~valid_mask], torch.zeros((372, 128), dtype=out_padded_train.dtype)
    )

    bn_after_padded = _snapshot_bn_stats(ext_train_padded)
    bn_after_unpadded = _snapshot_bn_stats(ext_train_unpadded)
    for name in bn_before:
        mean_p, var_p, num_p = bn_after_padded[name]
        mean_u, var_u, num_u = bn_after_unpadded[name]
        _, _, num_0 = bn_before[name]
        assert int(num_p.item()) == int(num_0.item()) + 1, f"{name} did not update in train()"
        assert torch.equal(num_p, num_u)
        assert torch.allclose(mean_p, mean_u, atol=1e-6), f"{name}.running_mean mismatch"
        assert torch.allclose(var_p, var_u, atol=1e-6), f"{name}.running_var mismatch"

    del out_padded_eval, out_unpadded_eval, out_padded_train, out_unpadded_train
    gc.collect()


def test_padded_recurrent_ppo_backward_gradients_match_unpadded():
    """Verify full masked RecurrentPPO loss backward through padded 500-row minibatch
    produces finite gradients matching an unpadded reference across PointNet++, scalar MLP,
    and both actor/critic LSTMs with zero autograd errors.
    """
    args = _load_default_args()
    policy_kwargs = train.build_policy_kwargs(args)
    env = _DummyNBVEnv(num_points=1024, seed=7)

    torch.manual_seed(42)
    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )
    policy_padded = model.policy
    policy_unpadded = copy.deepcopy(policy_padded)
    policy_padded.set_training_mode(True)
    policy_unpadded.set_training_mode(True)

    # 10 sequences x 50 steps = 500 padded rows (16 valid rows + 484 zero-padded rows)
    seq_lengths = [4, 3, 2, 1, 1, 1, 1, 1, 1, 1]
    max_length = 50
    n_seq = len(seq_lengths)
    n_valid = sum(seq_lengths)
    padded_obs, unpadded_obs, valid_mask, valid_idx = _make_padded_sequence_batch(
        seq_lengths=seq_lengths, max_length=max_length, num_points=1024, seed=99
    )
    assert padded_obs["current_point_cloud"].shape == (500, 3, 1024)

    gen = torch.Generator().manual_seed(1234)
    unpadded_actions = torch.rand((n_valid, 3), generator=gen) * 2.0 - 1.0
    unpadded_old_log_prob = torch.randn((n_valid,), generator=gen)
    unpadded_advantages = torch.randn((n_valid,), generator=gen)
    unpadded_advantages = (unpadded_advantages - unpadded_advantages.mean()) / (
        unpadded_advantages.std() + 1e-8
    )
    unpadded_returns = torch.randn((n_valid,), generator=gen)

    padded_actions = torch.zeros((n_seq * max_length, 3), dtype=torch.float32)
    padded_actions[valid_idx] = unpadded_actions
    padded_old_log_prob = torch.zeros((n_seq * max_length,), dtype=torch.float32)
    padded_old_log_prob[valid_idx] = unpadded_old_log_prob
    padded_advantages = torch.zeros((n_seq * max_length,), dtype=torch.float32)
    padded_advantages[valid_idx] = unpadded_advantages
    padded_returns = torch.zeros((n_seq * max_length,), dtype=torch.float32)
    padded_returns[valid_idx] = unpadded_returns

    # Mark first step of every sequence (and one mid-sequence step in seq 0) as episode_start
    padded_ep_starts = torch.zeros((n_seq * max_length,), dtype=torch.float32)
    for s in range(n_seq):
        padded_ep_starts[s * max_length] = 1.0
    padded_ep_starts[2] = 1.0  # mid-sequence reset inside sequence 0 (length 4)
    unpadded_ep_starts = padded_ep_starts[valid_idx]

    h0_pi = torch.randn((1, n_seq, 256), generator=gen)
    c0_pi = torch.randn((1, n_seq, 256), generator=gen)
    h0_vf = torch.randn((1, n_seq, 256), generator=gen)
    c0_vf = torch.randn((1, n_seq, 256), generator=gen)
    lstm_states_a = RNNStates(
        pi=(h0_pi.clone(), c0_pi.clone()),
        vf=(h0_vf.clone(), c0_vf.clone()),
    )

    clip_range = 0.2
    ent_coef = 0.02
    vf_coef = 0.5

    # --- Forward + backward on padded 500-row minibatch ---
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(policy_padded.features_extractor)
    try:
        policy_padded.zero_grad()
        torch.manual_seed(777)
        values_a, log_prob_a, entropy_a = policy_padded.evaluate_actions(
            padded_obs, padded_actions, lstm_states_a, padded_ep_starts
        )
        assert sa1_b == [n_valid], f"Expected sa1 batch [{n_valid}], got {sa1_b}"
        assert sa2_b == [n_valid], f"Expected sa2 batch [{n_valid}], got {sa2_b}"

        values_a = values_a.flatten()
        ratio_a = torch.exp(log_prob_a - padded_old_log_prob)
        pg1_a = padded_advantages * ratio_a
        pg2_a = padded_advantages * torch.clamp(ratio_a, 1.0 - clip_range, 1.0 + clip_range)
        policy_loss_a = -torch.mean(torch.min(pg1_a, pg2_a)[valid_mask])
        value_loss_a = torch.mean(((padded_returns - values_a) ** 2)[valid_mask])
        entropy_loss_a = -torch.mean(entropy_a[valid_mask])
        loss_a = policy_loss_a + ent_coef * entropy_loss_a + vf_coef * value_loss_a
        loss_a.backward()
    finally:
        for h in hooks:
            h.remove()

    # --- Reference forward + backward on 100% unpadded sequences ---
    policy_unpadded.zero_grad()
    torch.manual_seed(777)
    valid_feats_b = policy_unpadded.extract_features(unpadded_obs)

    latent_pi_seqs = []
    latent_vf_seqs = []
    offset = 0
    for s, length in enumerate(seq_lengths):
        seq_feats = valid_feats_b[offset : offset + length]
        seq_ep = unpadded_ep_starts[offset : offset + length]
        offset += length
        st_pi = (h0_pi[:, s : s + 1, :].clone(), c0_pi[:, s : s + 1, :].clone())
        st_vf = (h0_vf[:, s : s + 1, :].clone(), c0_vf[:, s : s + 1, :].clone())
        l_pi, _ = policy_unpadded._process_sequence(
            seq_feats, st_pi, seq_ep, policy_unpadded.lstm_actor
        )
        l_vf, _ = policy_unpadded._process_sequence(
            seq_feats, st_vf, seq_ep, policy_unpadded.lstm_critic
        )
        latent_pi_seqs.append(l_pi)
        latent_vf_seqs.append(l_vf)

    latent_pi_b = policy_unpadded.mlp_extractor.forward_actor(torch.cat(latent_pi_seqs, dim=0))
    latent_vf_b = policy_unpadded.mlp_extractor.forward_critic(torch.cat(latent_vf_seqs, dim=0))
    dist_b = policy_unpadded._get_action_dist_from_latent(latent_pi_b)
    log_prob_b = dist_b.log_prob(unpadded_actions)
    entropy_b = dist_b.entropy()
    values_b = policy_unpadded.value_net(latent_vf_b).flatten()

    ratio_b = torch.exp(log_prob_b - unpadded_old_log_prob)
    pg1_b = unpadded_advantages * ratio_b
    pg2_b = unpadded_advantages * torch.clamp(ratio_b, 1.0 - clip_range, 1.0 + clip_range)
    policy_loss_b = -torch.mean(torch.min(pg1_b, pg2_b))
    value_loss_b = torch.mean((unpadded_returns - values_b) ** 2)
    entropy_loss_b = -torch.mean(entropy_b)
    loss_b = policy_loss_b + ent_coef * entropy_loss_b + vf_coef * value_loss_b
    loss_b.backward()

    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    assert torch.allclose(loss_a.detach(), loss_b.detach(), atol=1e-5)

    checked_groups = {"sa": 0, "scalar_mlp": 0, "lstm_actor": 0, "lstm_critic": 0}
    for (name_a, param_a), (name_b, param_b) in zip(
        policy_padded.named_parameters(), policy_unpadded.named_parameters()
    ):
        assert name_a == name_b
        assert param_a.grad is not None, f"Missing grad on padded policy param {name_a}"
        assert param_b.grad is not None, f"Missing grad on unpadded policy param {name_b}"
        assert torch.isfinite(param_a.grad).all(), f"Non-finite grad on {name_a}"
        # Conv2d biases immediately followed by BatchNorm2d have exact zero analytical
        # gradient and accumulate ~1e-5 float32 cancellation noise across B*32*512 elements.
        atol = 1e-4 if (".mlp_convs." in name_a and name_a.endswith(".bias")) else 1e-5
        assert torch.allclose(param_a.grad, param_b.grad, atol=atol, rtol=1e-4), (
            f"Gradient mismatch on {name_a}: max_diff={(param_a.grad - param_b.grad).abs().max().item()}"
        )
        if ".sa1." in name_a or ".sa2." in name_a or ".sa3." in name_a:
            checked_groups["sa"] += 1
        elif "scalar_mlp" in name_a:
            checked_groups["scalar_mlp"] += 1
        elif "lstm_actor" in name_a:
            checked_groups["lstm_actor"] += 1
        elif "lstm_critic" in name_a:
            checked_groups["lstm_critic"] += 1

    for group, count in checked_groups.items():
        assert count > 0, f"Expected gradients verified for group {group}"

    # BatchNorm running stats also match identically
    bn_a = _snapshot_bn_stats(policy_padded.features_extractor)
    bn_b = _snapshot_bn_stats(policy_unpadded.features_extractor)
    for name in bn_a:
        assert torch.allclose(bn_a[name][0], bn_b[name][0], atol=1e-6)
        assert torch.allclose(bn_a[name][1], bn_b[name][1], atol=1e-6)

    gc.collect()


def test_feature_extractor_padding_and_chunking_edge_cases():
    """Cover edge cases:
    - max_chunk_size default & validation
    - n_valid == 0 (all-zero padded batch)
    - n_valid == 1 in train() mode (both padded & fast path, BN restore on normal & exception paths)
    - n_valid == 200 chunking under default max_chunk_size=128 (forward hooks -> [128, 72])
    - n_valid == 129 tail-chunk-of-size-1 in train() mode (default max_chunk_size=128 -> [128, 1])
      plus full autograd backward on tail-chunk-of-size-1 (max_chunk_size=8, n_valid=9 -> [8, 1])
    - single-step batch_size == 1 eval (benchmark.py path)
    - real-env boundary observation (zero fuel/steps/pc, ||cam||==1.12, ||sun||==1.0) never skipped
    """
    obs_space = _make_obs_space(num_points=1024)
    ext = PointNetFeatureExtractionContinuous(obs_space, features_dim=128)
    assert ext.max_chunk_size == 128

    with pytest.raises(ValueError, match="max_chunk_size"):
        PointNetFeatureExtractionContinuous(obs_space, features_dim=128, max_chunk_size=0)
    with pytest.raises(ValueError, match="max_chunk_size"):
        PointNetFeatureExtractionContinuous(obs_space, features_dim=128, max_chunk_size=-4)

    # 1) n_valid == 0 (all-zero padded batch)
    zero_obs = {
        k: torch.zeros((16,) + v.shape, dtype=torch.float32)
        for k, v in obs_space.spaces.items()
    }
    for is_train in (False, True):
        ext.train(is_train)
        bn_before = _snapshot_bn_stats(ext)
        sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
        try:
            out_zero = ext(zero_obs)
        finally:
            for h in hooks:
                h.remove()
        assert sa1_b == [] and sa2_b == [], "PointNet++ must not run when n_valid == 0"
        assert out_zero.shape == (16, 128)
        assert out_zero.dtype == torch.float32
        assert torch.equal(out_zero, torch.zeros((16, 128), dtype=torch.float32))
        bn_after = _snapshot_bn_stats(ext)
        for name in bn_before:
            assert torch.equal(bn_before[name][0], bn_after[name][0])
            assert torch.equal(bn_before[name][1], bn_after[name][1])
            assert torch.equal(bn_before[name][2], bn_after[name][2])

    # 2) n_valid == 1 in train() mode (padded batch with 1 valid row at index 7 + fast path B=1)
    ext.train()
    single_valid = _make_valid_obs_batch(1, num_points=1024, seed=55)
    padded_one = {
        k: torch.zeros((16,) + v.shape[1:], dtype=v.dtype) for k, v in single_valid.items()
    }
    for k, v in single_valid.items():
        padded_one[k][7] = v[0]

    bn_before_1 = _snapshot_bn_stats(ext)
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
    try:
        ext.zero_grad()
        out_one = ext(padded_one)
        assert sa1_b == [1] and sa2_b == [1]
        out_one[7].pow(2).mean().backward()
    finally:
        for h in hooks:
            h.remove()

    assert out_one.shape == (16, 128)
    assert torch.isfinite(out_one).all()
    other_rows = torch.cat([out_one[:7], out_one[8:]], dim=0)
    assert torch.equal(other_rows, torch.zeros((15, 128), dtype=out_one.dtype))

    # Every BatchNorm submodule must be back in train() mode and have untouched running stats
    for name, sub in ext.named_modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d)):
            assert sub.training is True, f"{name} was not restored to train() mode"
    bn_after_1 = _snapshot_bn_stats(ext)
    for name in bn_before_1:
        assert torch.equal(bn_before_1[name][0], bn_after_1[name][0])
        assert torch.equal(bn_before_1[name][1], bn_after_1[name][1])
        assert torch.equal(bn_before_1[name][2], bn_after_1[name][2])
    for name, param in ext.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad: {name}"

    # Fast-path B == 1 in train() mode + try/finally restore on exception
    ext.zero_grad()
    out_fast_one = ext(single_valid)
    assert out_fast_one.shape == (1, 128) and torch.isfinite(out_fast_one).all()
    out_fast_one.pow(2).mean().backward()

    def _boom(_mod, _inp):
        raise RuntimeError("boom_in_sa1")

    boom_hook = ext.sa1.register_forward_pre_hook(_boom)
    try:
        with pytest.raises(RuntimeError, match="boom_in_sa1"):
            ext(single_valid)
    finally:
        boom_hook.remove()
    for name, sub in ext.named_modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d)):
            assert sub.training is True, f"{name} not restored to train() after exception"

    # 3) n_valid == 200 (default max_chunk_size=128 -> chunks [128, 72])
    obs_200 = _make_valid_obs_batch(200, num_points=1024, seed=66)
    ext.eval()
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
    try:
        with torch.no_grad():
            out_200 = ext(obs_200)
    finally:
        for h in hooks:
            h.remove()
    assert sa1_b == [128, 72], f"Expected chunk sizes [128, 72] in sa1, got {sa1_b}"
    assert sa2_b == [128, 72], f"Expected chunk sizes [128, 72] in sa2, got {sa2_b}"
    assert out_200.shape == (200, 128) and torch.isfinite(out_200).all()
    del obs_200, out_200
    gc.collect()

    # 4) n_valid == 129 in train() mode (tail chunk of size 1 under default max_chunk_size=128)
    padded_129, _, valid_mask_129, _ = _make_padded_sequence_batch(
        seq_lengths=[50, 50, 29], max_length=50, num_points=1024, seed=77
    )
    assert int(valid_mask_129.sum().item()) == 129
    ext.train()
    bn_before_129 = _snapshot_bn_stats(ext)
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
    try:
        with torch.no_grad():
            out_129 = ext(padded_129)
    finally:
        for h in hooks:
            h.remove()
    assert sa1_b == [128, 1], f"Expected chunk sizes [128, 1] in sa1, got {sa1_b}"
    assert sa2_b == [128, 1], f"Expected chunk sizes [128, 1] in sa2, got {sa2_b}"
    assert out_129.shape == (150, 128) and torch.isfinite(out_129).all()
    assert torch.equal(
        out_129[~valid_mask_129], torch.zeros((21, 128), dtype=out_129.dtype)
    )
    for name, sub in ext.named_modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d)):
            assert sub.training is True, f"{name} not restored to train() after [128, 1] chunking"
    bn_after_129 = _snapshot_bn_stats(ext)
    for name in bn_before_129:
        # Only the 128-row chunk should increment num_batches_tracked; the size-1 tail uses eval()
        assert int(bn_after_129[name][2].item()) == int(bn_before_129[name][2].item()) + 1
    del padded_129, out_129
    gc.collect()

    # Full autograd backward on tail chunk of size 1 (max_chunk_size=8, n_valid=9 -> [8, 1])
    # and multi-chunk non-unit tail (n_valid=13 -> [8, 5]) in train() mode
    ext_chunk8 = PointNetFeatureExtractionContinuous(obs_space, features_dim=128, max_chunk_size=8)
    ext_chunk8.train()
    for n_v, expected_chunks in ((9, [8, 1]), (13, [8, 5])):
        padded_c, _, vmask_c, vidx_c = _make_padded_sequence_batch(
            seq_lengths=[n_v], max_length=16, num_points=1024, seed=80 + n_v
        )
        sa1_c, sa2_c, hooks_c = _attach_sa_batch_hooks(ext_chunk8)
        try:
            ext_chunk8.zero_grad()
            out_c = ext_chunk8(padded_c)
            assert sa1_c == expected_chunks
            assert sa2_c == expected_chunks
            out_c[vidx_c].pow(2).mean().backward()
        finally:
            for h in hooks_c:
                h.remove()
        assert torch.isfinite(out_c).all()
        assert torch.equal(
            out_c[~vmask_c], torch.zeros((16 - n_v, 128), dtype=out_c.dtype)
        )
        for name, param in ext_chunk8.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad: {name}"

    # 5) Single-step batch_size == 1 eval (benchmark.py path)
    ext.eval()
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
    try:
        with torch.no_grad():
            torch.manual_seed(321)
            out_eval_b1 = ext(single_valid)
            assert sa1_b == [1] and sa2_b == [1]
            torch.manual_seed(321)
            out_eval_padded_b1 = ext(padded_one)
    finally:
        for h in hooks:
            h.remove()
    assert out_eval_b1.shape == (1, 128) and torch.isfinite(out_eval_b1).all()
    assert torch.allclose(out_eval_b1[0], out_eval_padded_b1[7], atol=1e-5)

    # Also test RecurrentPPO.predict() single-step eval path
    args = _load_default_args()
    eval_env = _DummyNBVEnv(num_points=1024, seed=17)
    eval_model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=eval_env,
        policy_kwargs=train.build_policy_kwargs(args),
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
    )
    obs0, _ = eval_env.reset(seed=17)
    sa1_e, sa2_e, hooks_e = _attach_sa_batch_hooks(eval_model.policy.features_extractor)
    try:
        act, st = eval_model.predict(
            obs0, state=None, episode_start=np.ones((1,), dtype=bool), deterministic=True
        )
    finally:
        for h in hooks_e:
            h.remove()
    assert sa1_e == [1] and sa2_e == [1]
    assert act.shape == (3,) and np.isfinite(act).all()
    assert np.isfinite(st[0]).all() and np.isfinite(st[1]).all()

    # 6) Real-env boundary obs (zero fuel/time/steps/visited/pc, ||cam||==1.12, ||sun||==1.0)
    boundary_obs = {
        "current_point_cloud": torch.zeros((1, 3, 1024), dtype=torch.float32),
        "camera_position": torch.tensor([[1.12, 0.0, 0.0]], dtype=torch.float32),
        "sun_direction": torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        "fuel_remaining": torch.zeros((1, 1), dtype=torch.float32),
        "time_remaining": torch.zeros((1, 1), dtype=torch.float32),
        "steps_remaining": torch.zeros((1, 1), dtype=torch.float32),
        "visited_directions": torch.zeros((1, 6), dtype=torch.float32),
    }
    sa1_b, sa2_b, hooks = _attach_sa_batch_hooks(ext)
    try:
        with torch.no_grad():
            out_boundary = ext(boundary_obs)
    finally:
        for h in hooks:
            h.remove()
    assert sa1_b == [1] and sa2_b == [1], "Real observation must never be skipped as zero-padding"
    assert out_boundary.shape == (1, 128) and torch.isfinite(out_boundary).all()
    assert not torch.equal(out_boundary, torch.zeros_like(out_boundary))
    gc.collect()
