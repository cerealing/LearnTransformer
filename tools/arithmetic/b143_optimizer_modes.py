import torch
from bitsandbytes.optim import AdamW8bit


class BatchedSyncAdamW8bit(AdamW8bit):
    """Launch updates in one CUDA stream and synchronize once per optimizer step."""

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("A closure is unsupported for this CUDA optimizer")
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
        for group_index, group in enumerate(self.param_groups):
            for param_index, parameter in enumerate(group["params"]):
                if parameter.grad is not None:
                    if not self.state[parameter]:
                        self.init_state(group, parameter, group_index, param_index)
                    self.update_step(group, parameter, group_index, param_index)
        torch.cuda.synchronize()


class HostStateAdamW8bit(BatchedSyncAdamW8bit):
    """Keep quantized moments in RAM and update them through reusable GPU scratch buffers."""

    mutable_keys = frozenset(("state1", "state2", "absmax1", "absmax2", "unorm_vec"))

    def __init__(self, params, *, host_limit_gib, **kwargs):
        super().__init__(params, **kwargs)
        self.host_limit = float(host_limit_gib) * 2**30
        self.host_parameters = set()
        self.host_bytes = 0
        self.scratch = {}
        self.maps = {}

    @staticmethod
    def _state_bytes(state):
        return sum(value.numel() * value.element_size() for key, value in state.items()
                   if key in HostStateAdamW8bit.mutable_keys and torch.is_tensor(value))

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict, move_to_device=False)
        self.host_parameters.clear()
        self.host_bytes = 0
        self.scratch.clear()
        self.maps.clear()
        largest = sorted(self.state, key=lambda p: self._state_bytes(self.state[p]), reverse=True)
        capacities = {}
        for param in largest:
            if not torch.is_tensor(param):
                continue
            state = self.state[param]
            offload = self._state_bytes(state) > 0 and self.host_bytes < self.host_limit
            if offload:
                self.host_parameters.add(param)
                self.host_bytes += self._state_bytes(state)
                for key, value in list(state.items()):
                    if not torch.is_tensor(value):
                        continue
                    if key in self.mutable_keys:
                        value = value.cpu().contiguous().pin_memory()
                        state[key] = value
                        buffer = (key, value.dtype)
                        capacities[buffer] = max(capacities.get(buffer, 0), value.numel())
                    else:
                        # Quantization maps are tiny, immutable and identical across most tensors.
                        identity = (key, value.cpu().contiguous().numpy().tobytes())
                        if identity not in self.maps:
                            self.maps[identity] = value.to(param.device)
                        state[key] = self.maps[identity]
            else:
                for key, value in list(state.items()):
                    if torch.is_tensor(value):
                        state[key] = value.to(param.device)
        if self.host_parameters:
            device = next(iter(self.host_parameters)).device
            self.scratch = {buffer: torch.empty(size, dtype=buffer[1], device=device)
                            for buffer, size in capacities.items()}
        self.check_overrides()
        self.initialized = True

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        if p not in self.host_parameters:
            return super().update_step(group, p, gindex, pindex)
        if torch.cuda.current_stream(p.device) != torch.cuda.default_stream(p.device):
            raise RuntimeError("The host-state updates require the default CUDA stream")
        host = self.state[p]
        device = host.copy()
        for key, value in host.items():
            if key in self.mutable_keys and torch.is_tensor(value):
                view = self.scratch[key, value.dtype][:value.numel()].view_as(value)
                device[key] = view.copy_(value, non_blocking=True)
        self.state[p] = device
        try:
            super().update_step(group, p, gindex, pindex)
            host["step"] = device["step"]
            for key, value in host.items():
                if key in self.mutable_keys and torch.is_tensor(value):
                    value.copy_(device[key], non_blocking=True)
        finally:
            self.state[p] = host


def optimizer_for_mode(groups, lr, mode):
    kwargs = {"lr": lr, "betas": (0.9, 0.95)}
    if mode == "gpu":
        return AdamW8bit(groups, **kwargs)
    if mode == "gpu-one-sync":
        return BatchedSyncAdamW8bit(groups, **kwargs)
    if mode == "host-all":
        return HostStateAdamW8bit(groups, host_limit_gib=float("inf"), **kwargs)
    if mode == "host-1g":
        return HostStateAdamW8bit(groups, host_limit_gib=1.0, **kwargs)
    raise ValueError(f"Unknown optimizer mode {mode!r}")
