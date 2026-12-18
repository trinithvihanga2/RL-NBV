import argparse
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
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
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
