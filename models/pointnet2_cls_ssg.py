import torch.nn as nn
import torch.nn.functional as F
from models.pointnet2_utils import PointNetSetAbstraction
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gym
import torch
from torchinfo import summary


class get_model(nn.Module):
    def __init__(self, num_class, normal_channel=True):
        super(get_model, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channel=in_channel,
            mlp=[64, 64, 128],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            radius=0.4,
            nsample=64,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=256 + 3,
            mlp=[256, 512, 1024],
            group_all=True,
        )
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, xyz):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        x = F.log_softmax(x, -1)

        return x, l3_points


class PointNetFeatureExtraction(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        in_channel = 3
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channel=in_channel,
            mlp=[64, 64, 128],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            radius=0.4,
            nsample=64,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=256 + 3,
            mlp=[256, 512, 1024],
            group_all=True,
        )
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, features_dim - 33)

    def forward(self, observations: gym.spaces.Dict):
        xyz = observations["current_point_cloud"]
        viewstate = observations["view_state"]
        B, _, _ = xyz.shape
        norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        x = F.softmax(x, -1)
        x = torch.cat([x, viewstate], dim=1)
        return x


class PointNetFeatureExtractionContinuous(BaseFeaturesExtractor):
    """
    Feature extractor for continuous-action PPO.
    Drops view_state (33-dim), adds camera_pos (3), sun_direction (3),
    fuel_remaining (1), time_remaining (1), steps_remaining (1),
    visited_directions (6) → 15 scalars total.
    PointNet FC head outputs 64 dims and scalar MLP outputs 64 dims; concat → 128 total.
    """
    SCALAR_DIM = 15  # camera_pos(3) + sun_direction(3) + fuel(1) + time(1) + steps(1) + visited_dirs(6)

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        max_chunk_size: int = 128,
    ):
        super().__init__(observation_space, features_dim)
        if max_chunk_size <= 0:
            raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")
        self.max_chunk_size = int(max_chunk_size)

        # PointNet++ SA layers (identical to discrete version for pretrained transfer)
        in_channel = 3
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32,
            in_channel=in_channel, mlp=[64, 64, 128], group_all=False
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64,
            in_channel=128 + 3, mlp=[128, 128, 256], group_all=False
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None,
            in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True
        )
        
        pc_out_dim = features_dim // 2
        scalar_out_dim = features_dim - pc_out_dim

        # Disable dropout for on-policy PPO stability (prevents rollout/train ratio mismatch)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Identity()
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Identity()
        self.fc3 = nn.Linear(256, pc_out_dim)

        # Dedicated MLP embedding for orbital/pose/resource scalars
        self.scalar_mlp = nn.Sequential(
            nn.Linear(self.SCALAR_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, scalar_out_dim),
            nn.Tanh(),
        )

    def _forward_chunk(self, xyz: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Run PointNet++ and scalar MLP on a contiguous micro-batch of valid rows."""
        B = xyz.shape[0]
        scalar_feat = self.scalar_mlp(scalars)             # (B, scalar_out_dim)

        training_bns = []
        if B == 1 and (self.training or self.bn1.training or self.bn2.training):
            training_bns = [
                m
                for m in self.modules()
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.training
            ]
            for m in training_bns:
                m.eval()

        try:
            norm = None
            l1_xyz, l1_points = self.sa1(xyz, norm)
            l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
            l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
            x = l3_points.view(B, 1024)
            x = self.drop1(F.relu(self.bn1(self.fc1(x))))
            x = self.drop2(F.relu(self.bn2(self.fc2(x))))
            x = self.fc3(x)
            x = torch.tanh(x)  # bound to [-1, 1] for scale consistency
        finally:
            for m in training_bns:
                m.train()

        return torch.cat([x, scalar_feat], dim=1)          # (B, features_dim)

    def _forward_valid(self, xyz: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Process valid rows in micro-batches capped at `self.max_chunk_size`."""
        n_valid = xyz.shape[0]
        if n_valid <= self.max_chunk_size:
            return self._forward_chunk(xyz, scalars)

        chunks = [
            self._forward_chunk(
                xyz[start : start + self.max_chunk_size],
                scalars[start : start + self.max_chunk_size],
            )
            for start in range(0, n_valid, self.max_chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def forward(self, observations: gym.spaces.Dict):
        # Process point cloud and orbital/pose/resource scalars
        xyz = observations["current_point_cloud"]          # (B, 3, N)
        cam = observations["camera_position"]              # (B, 3)
        sun = observations["sun_direction"]                # (B, 3)
        fuel = observations["fuel_remaining"]              # (B, 1)
        time_ = observations["time_remaining"]             # (B, 1)
        steps_ = observations["steps_remaining"]           # (B, 1)
        visited = observations["visited_directions"]       # (B, 6)

        scalars = torch.cat(
            [cam, sun, fuel, time_, steps_, visited], dim=1
        )  # (B, 15)

        B = xyz.shape[0]
        if B == 0:
            return torch.zeros(
                (0, self._features_dim), dtype=xyz.dtype, device=xyz.device
            )

        # Detect exact zero-padded rows emitted by RecurrentDictRolloutBuffer's
        # pad_sequence(..., padding_value=0.0). Every real observation has
        # ||camera_position|| == 1.12 and ||sun_direction|| == 1.0, so checking
        # max-abs > 0 across the observation tensors never flags real rows.
        with torch.no_grad():
            valid_mask = (scalars.abs().amax(dim=1) > 0) | (xyz.abs().amax(dim=(1, 2)) > 0)
            all_valid = bool(valid_mask.all().item())

        # Fast path: no zero-padded rows -> skip nonzero/index_select/index_copy overhead
        if all_valid:
            return self._forward_valid(xyz, scalars)

        # Unpadded path: extract only valid rows to avoid OOM and BatchNorm pollution
        valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            return torch.zeros(
                (B, self._features_dim), dtype=xyz.dtype, device=xyz.device
            )

        valid_feats = self._forward_valid(
            xyz.index_select(0, valid_idx),
            scalars.index_select(0, valid_idx),
        )
        out = torch.zeros(
            (B, self._features_dim), dtype=valid_feats.dtype, device=valid_feats.device
        )
        return out.index_copy(0, valid_idx, valid_feats)


class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred, target, trans_feat):
        total_loss = F.nll_loss(pred, target)

        return total_loss


if __name__ == "__main__":
    import os
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    input = torch.randn((8, 3, 2048))
    model = get_model(num_class=128, normal_channel=False)
    x, l3_points = model(input)
    print("x size: {}", x.size())
    print("l3_points size: {}", l3_points.size())

    # torchinfo
    summary(model, input_size=(32, 3, 512))
