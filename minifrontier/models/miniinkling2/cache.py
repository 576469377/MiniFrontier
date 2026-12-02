"""Per-visit incremental K/V and convolution state for Inkling's shared core."""

from copy import copy

import torch


class MiniInkling2Cache:
    def __init__(self):
        self.length = 0
        self.kv = {}
        self.conv = {}
        self.valid = None
        self.passes = None
        self.owner = None
        self._windows = {}

    def stage(self, model, passes):
        if self.length and (self.owner is not model or self.passes != passes):
            raise ValueError("use a fresh cache for a different model or loop count")
        pending = copy(self)
        pending.kv = self.kv.copy()
        pending.conv = self.conv.copy()
        pending.owner = model
        pending.passes = passes
        return pending

    def update(self, keys, values, layer_idx, **kwargs):
        if layer_idx in self.kv:
            old_keys, old_values = self.kv[layer_idx]
            keys = torch.cat((old_keys, keys), dim=2)
            values = torch.cat((old_values, values), dim=2)
        window = self._windows.get(layer_idx)
        if window is None:
            self.kv[layer_idx] = (keys.detach(), values.detach())
        else:
            # Clone so that cropping a view releases the longer backing storage.
            start = max(0, keys.size(2) - window + 1)
            self.kv[layer_idx] = (
                keys[:, :, start:].detach().clone(),
                values[:, :, start:].detach().clone(),
            )
        return keys, values

    def update_conv_state(self, hidden, layer_idx, *, state_idx, conv_kernel_size):
        slot = layer_idx, state_idx
        if slot in self.conv:
            hidden = torch.cat((self.conv[slot], hidden), dim=-1)
        start = max(0, hidden.size(-1) - conv_kernel_size + 1)
        self.conv[slot] = hidden[..., start:].detach().clone()
        return hidden

    def commit(self, pending):
        self.__dict__.update(pending.__dict__)
