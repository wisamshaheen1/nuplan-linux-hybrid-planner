# ===== Enhanced DDPG with ResNet-50 visual backbone =====
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from nuplan.planning.training.modeling.models.dynamics_layers.deep_dynamical_system_layer import (
    DeepDynamicalSystemLayer,
)
from nuplan.planning.training.modeling.models.dynamics_layers.kinematic_bicycle_layer_rear_axle import (
    KinematicBicycleLayerRearAxle,
)

# ---------------------------------------------------------
# ResNet-50 backbone that accepts 4-channel rasters
# ---------------------------------------------------------
class ResNet50Backbone(nn.Module):
    """
    Outputs a 256-D feature vector per sample.
    Expects input as [B, 4, H, W] in range<REDACTED> consistent with your raster builder.
    """
    def __init__(self, in_channels: int = 4, out_dim: int = 256, freeze_stages: bool = True):
        super().__init__()
        rn = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)

        # Patch first conv (3->4 ch)
        w = rn.conv1.weight.data.clone()            # [64, 3, 7, 7]
        rn.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            rn.conv1.weight[:, :3] = w
            rn.conv1.weight[:, 3:] = w.mean(dim=1, keepdim=True)  # init 4th channel

        # (Optional) freeze early stages to stabilize
        if freeze_stages:
            for p in list(rn.layer1.parameters()) + list(rn.layer2.parameters()):
                p.requires_grad = False

        self.body = nn.Sequential(
            rn.conv1, rn.bn1, rn.relu, rn.maxpool,
            rn.layer1, rn.layer2, rn.layer3, rn.layer4,   # -> [B, 2048, H<REDACTED> W<REDACTED>
            nn.AdaptiveAvgPool2d((1, 1)),                 # -> [B, 2048, 1, 1]
        )
        self.proj = nn.Linear(2048, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x).flatten(1)      # [B, 2048]
        x = self.proj(x)                 # [B, 256]
        return x


# ---------------------------------------------------------
# Graph attention bits (unchanged, just cleaned)
# ---------------------------------------------------------
class GraphAttention(nn.Module):
    """Pool features from source to destination nodes with distance-based edges."""
    def __init__(self, src_feature_len, dst_feature_len, dist_threshold):
        super().__init__()
        self.dist_threshold = dist_threshold

        self.src_encoder = nn.Sequential(
            nn.Linear(src_feature_len, dst_feature_len),
            nn.ReLU()
        )
        self.dst_encoder = nn.Sequential(
            nn.Linear(dst_feature_len, dst_feature_len),
            nn.ReLU()
        )
        self.edge_dist_encoder = nn.Sequential(
            nn.Linear(2, dst_feature_len),
            nn.ReLU()
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(dst_feature_len * 3, dst_feature_len),
            nn.ReLU(),
            nn.Linear(dst_feature_len, dst_feature_len)
        )
        self.dst_feature_norm = nn.LayerNorm(dst_feature_len)
        self.output_linear = nn.Linear(dst_feature_len, dst_feature_len)

    def forward(self, src_node_features, src_node_pos, dst_node_features, dst_node_pos):
        # Allow single points [2] and batches [N,2]
        if src_node_pos.dim() == 1:
            src_node_pos = src_node_pos.unsqueeze(0)
        if dst_node_pos.dim() == 1:
            dst_node_pos = dst_node_pos.unsqueeze(0)

        # Build edges by distance threshold
        src_dst_dist = (src_node_pos.unsqueeze(1) - dst_node_pos.unsqueeze(0)).norm(dim=-1)
        mask = src_dst_dist <= self.dist_threshold
        edge_src_idx, edge_dst_idx = mask.nonzero(as_tuple=True)
        if edge_src_idx.numel() == 0:
            return dst_node_features

        # Squeeze optional [1, N, C] -> [N, C]
        if src_node_features.dim() == 3:
            src_node_features = src_node_features.squeeze(0)

        src_encoded = self.src_encoder(src_node_features)
        dst_encoded = self.dst_encoder(dst_node_features)
        edge_src_feats = src_encoded[edge_src_idx]
        edge_dst_feats = dst_encoded[edge_dst_idx]
        edge_dist = self.edge_dist_encoder(src_node_pos[edge_src_idx] - dst_node_pos[edge_dst_idx])

        edge_input = torch.cat([edge_src_feats, edge_dist, edge_dst_feats], dim=-1)
        edge_output = self.edge_encoder(edge_input)

        dst_output = dst_encoded.clone()
        dst_output.index_add_(0, edge_dst_idx.to(dst_output.device), edge_output)
        dst_output = self.dst_feature_norm(dst_output)
        dst_output = F.relu(dst_output)
        dst_output = self.output_linear(dst_output)

        return F.relu(dst_output + dst_node_features)


class Actor2LaneAttention(nn.Module):
    """
    Pools context from actor (ego visual embedding) to lane polylines.
    Expects:
      actor_features: [B, 256]  (from ResNet50Backbone)
      actor_centers:  [2] or [B,2]
      lane_features:  [N_lanes, 2] or [1, N_lanes, 2]
      lane_meta:      [N_lanes, 6] or [1, N_lanes, 6]
      lane_centers:   [N_lanes, 2] or [1, N_lanes, 2]
    Returns:
      [B?, N_lanes, 256]  (we wrap with unsqueeze(0) to match prior usage)
    """
    def __init__(self, actor_feature_len, lane_feature_len, lane_meta_len, num_layers, dist_threshold_m):
        super().__init__()
        self.lane_feature_proj = nn.Sequential(
            nn.Linear(2, lane_feature_len),
            nn.ReLU()
        )
        self.lane_meta_encoder = nn.Sequential(
            nn.Linear(lane_feature_len + lane_meta_len, lane_feature_len),
            nn.ReLU(),
            nn.Linear(lane_feature_len, lane_feature_len)
        )
        self.layers = nn.ModuleList([
            GraphAttention(actor_feature_len, lane_feature_len, dist_threshold_m)
            for _ in range(num_layers)
        ])

    def forward(self, actor_features, actor_centers, lane_features, lane_meta, lane_centers):
        # Normalize shapes to [N, ...]
        if lane_features.dim() == 3:
            lane_features = lane_features.squeeze(0)
        if lane_centers.dim() == 3:
            lane_centers = lane_centers.squeeze(0)
        if lane_meta.dim() == 3:
            lane_meta = lane_meta.squeeze(0)

        lane_features = self.lane_feature_proj(lane_features)  # 2 -> 256
        lane_features = self.lane_meta_encoder(torch.cat([lane_features, lane_meta], dim=-1))

        for layer in self.layers:
            lane_features = layer(
                src_node_features=actor_features,
                src_node_pos=actor_centers,
                dst_node_features=lane_features,
                dst_node_pos=lane_centers,
            )

        return lane_features.unsqueeze(0)  # [1, N_lanes, 256]


# ---------------------------------------------------------
# Actor (ResNet-50 visual encoder)
# ---------------------------------------------------------
class EnhancedDDPGActor(nn.Module):
    """
    Inputs:
      raster:      [B, 4, H, W]
      vector_map:  dict with keys: 'ego_position', 'lane_features', 'lane_meta', 'lane_centers'
    Output:
      controls: [B, 12, 2]
    """
    def __init__(self, input_channels: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.backbone = ResNet50Backbone(in_channels=input_channels, out_dim=256)

        self.map_attention = Actor2LaneAttention(
            actor_feature_len=256,
            lane_feature_len=256,
            lane_meta_len=6,
            num_layers=2,
            dist_threshold_m=50.0,
        )

        self.fc = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
        )
        # visual (256) + lane_context (256) -> 512 -> action(24)
        self.control_head = nn.Linear(256 + 256, 24)

        self.dynamics = DeepDynamicalSystemLayer(KinematicBicycleLayerRearAxle())

    def forward(self, raster, vector_map):
        # Visual features: [B, 256]
        visual_features = self.backbone(raster)
        visual_features = self.fc(visual_features)   # [B, 256]

        # Lane context pooled to [1, N, 256] then mean over N -> [256]
        lane_context = self.map_attention(
            actor_features=visual_features,               # [B,256] or [1,256]
            actor_centers=vector_map['ego_position'],     # [2] or [B,2]
            lane_features=vector_map['lane_features'],    # [N,2] (or [1,N,2])
            lane_meta=vector_map['lane_meta'],            # [N,6]
            lane_centers=vector_map['lane_centers'],      # [N,2]
        ).mean(dim=1, keepdim=True).squeeze(1)            # -> [B?, 256]

        # If the attention returned [256] for single sample, expand to [1,256]
        if lane_context.dim() == 1:
            lane_context = lane_context.unsqueeze(0)

        fused = torch.cat([visual_features, lane_context], dim=1)  # [B, 512]
        out = self.control_head(fused)                              # [B, 24]
        return out.view(-1, 12, 2)                                  # [B, 12, 2]


# ---------------------------------------------------------
# Critic (ResNet-50 visual encoder)
# ---------------------------------------------------------
class EnhancedDDPGCritic(nn.Module):
    """
    Q(s,a) network.
    Inputs:
      raster:      [B, 4, H, W]
      vector_map:  same dict as actor
      action:      [B, 12, 2] or [B, 24] or [12,2] (single)
    Output:
      [B, 1]
    """
    def __init__(self, input_channels: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.backbone = ResNet50Backbone(in_channels=input_channels, out_dim=256)

        self.map_attention = Actor2LaneAttention(
            actor_feature_len=256,
            lane_feature_len=256,
            lane_meta_len=6,
            num_layers=2,
            dist_threshold_m=50.0,
        )

        self.fc = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
        )
        # visual(256) + lane(256) + action(24) -> hidden -> 1
        self.q_head = nn.Sequential(
            nn.Linear(256 + 256 + 24, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, raster, vector_map, action):
        visual_features = self.backbone(raster)       # [B,256]
        visual_features = self.fc(visual_features)    # [B,256]

        lane_context = self.map_attention(
            actor_features=visual_features,
            actor_centers=vector_map['ego_position'],
            lane_features=vector_map['lane_features'],
            lane_meta=vector_map['lane_meta'],
            lane_centers=vector_map['lane_centers'],
        ).mean(dim=1)                                  # [B?,256] or [256]

        if lane_context.dim() == 1:
            lane_context = lane_context.unsqueeze(0)

        # Flatten action to [B,24]
        if action.ndim == 1:
            action_flat = action.unsqueeze(0)
        elif action.ndim == 3:
            action_flat = action.view(action.size(0), -1)
        else:
            action_flat = action

        fused = torch.cat([visual_features, lane_context, action_flat], dim=1)  # [B, 536]
        # Safety checks (helpful during bring-up; comment later for speed)
        assert fused.shape[1] == 256 + 256 + 24, f"fused dim mismatch: {fused.shape}"

        return self.q_head(fused)  # [B,1]


# ---------------------------------------------------------
# Simple wrapper (unchanged)
# ---------------------------------------------------------
class DDPGModelWrapper(nn.Module):
    def __init__(self, actor: nn.Module, critic: nn.Module):
        super().__init__()
        self.actor = actor
        self.critic = critic

    @torch.no_grad()
    def act(self, raster, vector_map):
        return self.actor(raster, vector_map)

    def q_value(self, raster, vector_map, action):
        return self.critic(raster, vector_map, action)






# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# from nuplan.planning.training.modeling.models.dynamics_layers.deep_dynamical_system_layer import \
#     DeepDynamicalSystemLayer
# from nuplan.planning.training.modeling.models.dynamics_layers.kinematic_bicycle_layer_rear_axle import \
#     KinematicBicycleLayerRearAxle
#
#
#
# import torchvision.models as tvm
# import torch.nn as nn
# import torch
#
#
# class ResNet50Backbone(nn.Module):
#     def __init__(self, in_channels=4, out_dim=256, freeze_stages=True):
#         super().__init__()
#         rn = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
#         # patch first conv to 4-ch
#         w = rn.conv1.weight.data                     # [64,3,7,7]
#         rn.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
#         with torch.no_grad():
#             rn.conv1.weight[:, :3] = w
#             rn.conv1.weight[:, 3:] = w.mean(dim=1, keepdim=True)  # init 4th channel
#         if freeze_stages:
#             for p in list(rn.layer1.parameters()) + list(rn.layer2.parameters()):
#                 p.requires_grad = False
#         self.body = nn.Sequential(
#             rn.conv1, rn.bn1, rn.relu, rn.maxpool,
#             rn.layer1, rn.layer2, rn.layer3, rn.layer4,  # output: 2048xH<REDACTED>
#             nn.AdaptiveAvgPool2d((1,1))
#         )
#         self.proj = nn.Linear(2048, out_dim)
#
#     def forward(self, x):               # x: [B,4,H,W]
#         f = self.body(x).flatten(1)     # [B,2048]
#         return self.proj(f)             # [B,out_dim]
#
#
# class GraphAttention(nn.Module):
#     """Graph attention module to pool features from source to destination nodes."""
#     def __init__(self, src_feature_len, dst_feature_len, dist_threshold):
#         super().__init__()
#         self.dist_threshold = dist_threshold
#
#         self.src_encoder = nn.Sequential(
#             nn.Linear(src_feature_len, dst_feature_len),
#             nn.ReLU()
#         )
#         self.dst_encoder = nn.Sequential(
#             nn.Linear(dst_feature_len, dst_feature_len),
#             nn.ReLU()
#         )
#         self.edge_dist_encoder = nn.Sequential(
#             nn.Linear(2, dst_feature_len),
#             nn.ReLU()
#         )
#
#         self.edge_encoder = nn.Sequential(
#             nn.Linear(dst_feature_len * 3, dst_feature_len),
#             nn.ReLU(),
#             nn.Linear(dst_feature_len, dst_feature_len)
#         )
#
#         self.dst_feature_norm = nn.LayerNorm(dst_feature_len)
#         self.output_linear = nn.Linear(dst_feature_len, dst_feature_len)
#
#     def forward(self, src_node_features, src_node_pos, dst_node_features, dst_node_pos):
#         if src_node_pos.dim() == 1:
#             src_node_pos = src_node_pos.unsqueeze(0)
#         if dst_node_pos.dim() == 1:
#             dst_node_pos = dst_node_pos.unsqueeze(0)
#
#         src_dst_dist = (src_node_pos.unsqueeze(1) - dst_node_pos.unsqueeze(0)).norm(dim=-1)
#         mask = src_dst_dist <= self.dist_threshold
#         edge_src_idx, edge_dst_idx = mask.nonzero(as_tuple=True)
#
#         if edge_src_idx.numel() == 0:
#             return dst_node_features
#
#         if src_node_features.dim() == 3:
#             src_node_features = src_node_features.squeeze(0)
#
#         src_encoded = self.src_encoder(src_node_features)
#         dst_encoded = self.dst_encoder(dst_node_features)
#         edge_src_feats = src_encoded[edge_src_idx]
#         edge_dst_feats = dst_encoded[edge_dst_idx]
#         edge_dist = self.edge_dist_encoder(src_node_pos[edge_src_idx] - dst_node_pos[edge_dst_idx])
#
#         edge_input = torch.cat([edge_src_feats, edge_dist, edge_dst_feats], dim=-1)
#         edge_output = self.edge_encoder(edge_input)
#
#         dst_output = dst_encoded.clone()
#         dst_output.index_add_(0, edge_dst_idx.to(dst_output.device), edge_output)
#         dst_output = self.dst_feature_norm(dst_output)
#         dst_output = F.relu(dst_output)
#         dst_output = self.output_linear(dst_output)
#
#         return F.relu(dst_output + dst_node_features)
#
#
#
#
# class Actor2LaneAttention(nn.Module):
#     def __init__(self, actor_feature_len, lane_feature_len, lane_meta_len, num_layers, dist_threshold_m):
#         super().__init__()
#         self.lane_feature_proj = nn.Sequential(
#             nn.Linear(2, lane_feature_len),   # 2 → 256
#             nn.ReLU()
#         )
#
#         self.lane_meta_encoder = nn.Sequential(
#             nn.Linear(lane_feature_len + lane_meta_len, lane_feature_len),
#             nn.ReLU(),
#             nn.Linear(lane_feature_len, lane_feature_len)
#         )
#
#         self.layers = nn.ModuleList([
#             GraphAttention(actor_feature_len, lane_feature_len, dist_threshold_m)
#             for _ in range(num_layers)
#         ])
#
#     def forward(self, actor_features, actor_centers, lane_features, lane_meta, lane_centers):
#         if lane_features.dim() == 3:
#             lane_features = lane_features.squeeze(0)
#         if lane_centers.dim() == 3:
#             lane_centers = lane_centers.squeeze(0)
#         if lane_meta.dim() == 3:
#             lane_meta = lane_meta.squeeze(0)
#
#         lane_features = self.lane_feature_proj(lane_features)  # ✅ Project to 256 first
#         lane_features = self.lane_meta_encoder(torch.cat([lane_features, lane_meta], dim=-1))
#
#         for layer in self.layers:
#             lane_features = layer(
#                 src_node_features=actor_features,
#                 src_node_pos=actor_centers,
#                 dst_node_features=lane_features,
#                 dst_node_pos=lane_centers
#             )
#
#         return lane_features.unsqueeze(0)
#
#
#
#
# class EnhancedDDPGActor(nn.Module):
#     def __init__(self, input_channels=4, hidden_dim=256):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(input_channels, 16, kernel_size=5, stride=2),
#             nn.ReLU(),
#             nn.Conv2d(16, 32, kernel_size=3, stride=2),
#             nn.ReLU(),
#             nn.Flatten()
#         )
#         self.conv_out_dim = self._get_conv_output(input_channels)
#
#         self.map_attention = Actor2LaneAttention(
#             actor_feature_len=256,
#             lane_feature_len=256,
#             lane_meta_len=6,
#             num_layers=2,
#             dist_threshold_m=50.0
#         )
#
#         self.fc = nn.Sequential(
#             nn.Linear(self.conv_out_dim, hidden_dim),
#             nn.ReLU(),
#         )
#         self.control_head = nn.Linear(256 + 256, 24)
#
#
#         self.dynamics = DeepDynamicalSystemLayer(KinematicBicycleLayerRearAxle())
#
#     def _get_conv_output(self, input_channels):
#         with torch.no_grad():
#             dummy = torch.zeros(1, input_channels, 224, 224)
#             return self.conv(dummy).shape[1]
#
#     def forward(self, raster, vector_map):
#         visual_features = self.conv(raster)
#         visual_features = self.fc(visual_features)
#
#         lane_context = self.map_attention(
#             actor_features=visual_features,
#             actor_centers=vector_map['ego_position'],
#             lane_features=vector_map['lane_features'],
#             lane_meta=vector_map['lane_meta'],
#             lane_centers=vector_map['lane_centers']
#         ).mean(dim=1, keepdim=True).squeeze(1)
#
#         fused = torch.cat([visual_features, lane_context], dim=1)
#         return self.control_head(fused).view(-1, 12, 2)
#
#
#
# class EnhancedDDPGCritic(nn.Module):
#     def __init__(self, input_channels=4, hidden_dim=256):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(input_channels, 16, kernel_size=5, stride=2),
#             nn.ReLU(),
#             nn.Conv2d(16, 32, kernel_size=3, stride=2),
#             nn.ReLU(),
#             nn.Flatten()
#         )
#         self.conv_out_dim = self._get_conv_output(input_channels)
#
#         self.map_attention = Actor2LaneAttention(
#             actor_feature_len=256,
#             lane_feature_len=256,
#             lane_meta_len=6,
#             num_layers=2,
#             dist_threshold_m=50.0
#         )
#
#         self.fc = nn.Sequential(
#             nn.Linear(self.conv_out_dim, hidden_dim),
#             nn.ReLU(),
#         )
#         self.q_head = nn.Sequential(
#             nn.Linear(256 + 256 + 24, hidden_dim),  # 536 total input
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#
#     def _get_conv_output(self, input_channels):
#         with torch.no_grad():
#             dummy = torch.zeros(1, input_channels, 224, 224)
#             return self.conv(dummy).shape[1]
#
#     def forward(self, raster, vector_map, action):
#         visual_features = self.conv(raster)
#         visual_features = self.fc(visual_features)
#
#         lane_context = self.map_attention(
#             actor_features=visual_features,
#             actor_centers=vector_map['ego_position'],
#             lane_features=vector_map['lane_features'],
#             lane_meta=vector_map['lane_meta'],
#             lane_centers=vector_map['lane_centers']
#         ).mean(dim=1)  # Only one mean!
#
#         if action.ndim == 1:
#             action_flat = action.unsqueeze(0)
#         else:
#             action_flat = action.view(action.size(0), -1)
#
#         fused = torch.cat([visual_features, lane_context, action_flat], dim=1)
#
#         assert visual_features.shape[1] == 256, f"visual_features shape: {visual_features.shape}"
#         assert lane_context.shape[1] == 256, f"lane_context shape: {lane_context.shape}"
#         assert action.view(action.size(0), -1).shape[1] == 24, f"action shape: {action.shape}"
#
#         return self.q_head(fused)
#
#
#
# class DDPGModelWrapper(nn.Module):
#     def __init__(self, actor, critic):
#         super().__init__()
#         self.actor = actor
#         self.critic = critic
#
#     def act(self, state):
#         with torch.no_grad():
#             return self.actor(state)
#
#     def q_value(self, state, action):
#         return self.critic(state, action)
