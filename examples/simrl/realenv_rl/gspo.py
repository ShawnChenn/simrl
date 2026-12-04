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
    slope, = torch.autograd.grad(loss, delta)
    return loss.item(), slope.item(), delta.detach().exp().item()
