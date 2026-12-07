"""PPO actor with a calibrated local velocity-feedback layer for the B601-RS."""

import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor

from .env import CONTROL_DT


class _FeedbackExtractor(MlpExtractor):
    """Keep the 38-input pretrained MLP and pass the full observation to the action head."""

    def forward_actor(self, features):
        latent = super().forward_actor(features[:, :38])
        return torch.cat((latent, features), dim=1)

    def forward_critic(self, features):
        return super().forward_critic(features[:, :38])


class LearnedServo(nn.Module):
    def __init__(self):
        super().__init__()
        # A quadratic in five joint angles has 21 terms. Each predicts a 6x3
        # local motion map and a 5x10 one-step servo response map.
        self.register_buffer("coefficients", torch.zeros(21, 68))
        self.register_buffer("angle_scale", torch.ones(5))
        self.register_buffer("angle_offset", torch.zeros(5))
        self.register_buffer("cross_terms", torch.triu_indices(5, 5))

    def forward(self, obs, raw_action):
        raw_action = raw_action.clamp(-1, 1)
        error = obs[:, 15:18]
        distance = torch.linalg.vector_norm(error, dim=1, keepdim=True)
        velocity = 4 * obs[:, 6:12]
        previous = 4 * obs[:, 38:44]

        cap = 0.0625 * (0.05 + 0.95 * ((distance - 0.001) / 0.049).clamp(0, 1))
        far_gain = 0.0625 * (0.015 + 0.985 * (distance / 0.075).clamp(max=1))
        approach = ((far_gain * raw_action - 1.2 * CONTROL_DT * velocity) / cap).clamp(-1, 1)

        angles = obs[:, :5] * self.angle_scale + self.angle_offset
        cross = angles[:, self.cross_terms[0]] * angles[:, self.cross_terms[1]]
        features = torch.cat((torch.ones_like(distance), angles, cross), dim=1)
        maps = features @ self.coefficients
        motion = maps[:, :18].reshape(-1, 6, 3)
        response = maps[:, 18:].reshape(-1, 5, 10)

        # The PPO output trims the local closing speed, without introducing a
        # constant displacement at zero error. The last wrist axis is damped.
        local_offset = torch.bmm(motion[:, :5], error.unsqueeze(2)).squeeze(2)
        desired = (0.26 / CONTROL_DT) * local_offset * (1 + 0.08 * raw_action[:, :5])
        state = torch.cat((0.85 * (desired - velocity[:, :5]),
                           previous[:, :5] - velocity[:, :5]), dim=1)
        correction = torch.bmm(response, state.unsqueeze(2)).squeeze(2)
        correction = correction + CONTROL_DT * (velocity[:, :5] + previous[:, :5]) / 2
        local = torch.cat((correction, -CONTROL_DT * velocity[:, 5:6]), dim=1) / cap
        local = local / local.abs().amax(dim=1, keepdim=True).clamp(min=1)
        blend = ((0.13 - distance) / 0.07).clamp(0, 1)
        return torch.lerp(approach, local, blend)


class FeedbackPolicy(ActorCriticPolicy):
    """All feedback weights travel inside the checkpoint. predict() needs only observations."""

    def _build_mlp_extractor(self):
        if self.features_dim != 44 or self.use_sde:
            raise ValueError("FeedbackPolicy requires the 44-value RS observation and diagonal Gaussian actions")
        self.mlp_extractor = _FeedbackExtractor(38, self.net_arch, self.activation_fn, self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.servo = LearnedServo()

    def _get_action_dist_from_latent(self, latent_pi):
        latent, obs = latent_pi.split((self.mlp_extractor.latent_dim_pi, 44), dim=1)
        mean = self.servo(obs, self.action_net(latent))
        return self.action_dist.proba_distribution(mean, self.log_std)
