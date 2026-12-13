# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GSPO objective for entire multi-turn trajectories."""

import torch


def group_advantages(rewards):
    values = torch.as_tensor(rewards, dtype=torch.float32)
    centered = values - values.mean()
    return (centered / values.std(unbiased=False).clamp_min(1e-6)).tolist()


def clipped_loss(mean_delta, advantage, clip_low, clip_high):
    ratio = mean_delta.exp()
    clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    return -torch.minimum(ratio * advantage, clipped_ratio * advantage)


def loss_and_slope(current, old, advantage, clip_low, clip_high):
    # Compute the GSPO derivative at the detached episode-level mean. The caller
    # backpropagates this fixed scalar through each turn's token log probabilities.
    delta = torch.tensor(current - old, dtype=torch.float32, requires_grad=True)
    loss = clipped_loss(delta, advantage, clip_low, clip_high)
    (slope,) = torch.autograd.grad(loss, delta)
    return loss.item(), slope.item(), delta.detach().exp().item()
