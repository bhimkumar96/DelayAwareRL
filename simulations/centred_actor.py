"""Continuous-action policies with a common, context-independent equilibrium."""

from copy import deepcopy

import torch
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.sac.policies import Actor as SACActor, SACPolicy
from stable_baselines3.td3.policies import Actor as TD3Actor, TD3Policy

from train import TanhMeanPolicy


def zero_physical_features(observation, width):
    """Preserve the measured age, active mode and every previous mode."""
    origin = observation.clone()
    origin[..., :width] = 0
    return origin


class CentredMlpExtractor(MlpExtractor):
    def __init__(self, *args, physical_width, centred=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_width = physical_width
        self.centred = centred

    def branch(self, network, features, origin):
        latent = network(features)
        if origin is not None:
            latent = latent - network(origin)
        return latent

    def forward_actor(self, features):
        origin = zero_physical_features(features, self.physical_width) if self.centred else None
        return self.branch(self.policy_net, features, origin)


class CentredPPOPolicy(TanhMeanPolicy):
    def __init__(self, *args, physical_width, centred=True, **kwargs):
        self.physical_width = physical_width
        self.centred = centred
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = CentredMlpExtractor(
            self.features_dim, self.net_arch, self.activation_fn,
            device=self.device, physical_width=self.physical_width, centred=self.centred,
        )

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.centred:
            with torch.no_grad():
                self.action_net.bias.zero_()
            self.action_net.bias.requires_grad_(False)


class GatedMlpExtractor(CentredMlpExtractor):
    """Blend two branches, retaining the original derivative at zero."""

    def __init__(self, *args, gate_radius, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate_radius = gate_radius
        self.anchor_net = deepcopy(self.policy_net)
        self.anchor_net.requires_grad_(False)

    def forward_actor(self, features):
        origin = zero_physical_features(features, self.physical_width) if self.centred else None
        norm_squared = features[..., :self.physical_width - 1].square().sum(dim=-1, keepdim=True)
        weight = norm_squared / (norm_squared + self.gate_radius ** 2)
        anchor = self.branch(self.anchor_net, features, origin)
        update = self.branch(self.policy_net, features, origin)
        return torch.lerp(anchor, update, weight)


class GatedPPOPolicy(CentredPPOPolicy):
    """Continue PPO training while holding the local action gain fixed."""

    def __init__(self, *args, gate_radius, **kwargs):
        self.gate_radius = gate_radius
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = GatedMlpExtractor(
            self.features_dim, self.net_arch, self.activation_fn,
            device=self.device, physical_width=self.physical_width, gate_radius=self.gate_radius,
            centred=self.centred,
        )

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net.requires_grad_(False)


class CentredSACActor(SACActor):
    def __init__(self, *args, physical_width, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_width = physical_width

    def get_action_dist_params(self, obs):
        mean, log_std, kwargs = super().get_action_dist_params(obs)
        origin = zero_physical_features(obs, self.physical_width)
        origin_features = self.extract_features(origin, self.features_extractor)
        origin_mean = self.mu(self.latent_pi(origin_features))
        return mean - origin_mean, log_std, kwargs


class CentredSACPolicy(SACPolicy):
    def __init__(self, *args, physical_width, **kwargs):
        self.physical_width = physical_width
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return CentredSACActor(**kwargs, physical_width=self.physical_width).to(self.device)


class CentredDDPGActor(TD3Actor):
    def __init__(self, *args, physical_width, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_width = physical_width
        self.mu = self.mu[:-1]

    def forward(self, obs):
        features = self.extract_features(obs, self.features_extractor)
        origin = zero_physical_features(features, self.physical_width)
        return torch.tanh(self.mu(features) - self.mu(origin))


class CentredDDPGPolicy(TD3Policy):
    def __init__(self, *args, physical_width, **kwargs):
        self.physical_width = physical_width
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return CentredDDPGActor(**kwargs, physical_width=self.physical_width).to(self.device)


POLICIES = {
    "PPO": CentredPPOPolicy,
    "SAC": CentredSACPolicy,
    "DDPG": CentredDDPGPolicy,
}
