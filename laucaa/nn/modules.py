"""
Core neural network modules implemented from first principles.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional
from laucaa.core.tensor import kaiming_uniform, zeros


class Parameter:
    """Simple parameter container that holds data and gradient."""

    def __init__(self, data: np.ndarray):
        if not isinstance(data, np.ndarray):
            raise TypeError("Parameter data must be a numpy.ndarray")
        self.data = data
        self.grad: Optional[np.ndarray] = None

    def __array__(self):
        return self.data

    @property
    def shape(self):
        return self.data.shape


class Module:
    """
    Base class for all neural network modules.

    Provides:
    - train() / eval() mode switching
    - parameters() / zero_grad()
    - state_dict() / load_state_dict() for checkpointing
    """

    def __init__(self):
        self.training = True

    def parameters(self) -> List[Parameter]:
        raise NotImplementedError

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def state_dict(self) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    """
    Fully-connected (dense) layer: y = x @ W + b

    Parameters
    ----------
    in_features, out_features : int
        Input and output dimensionality.
    bias : bool
        Whether to include a learnable bias.
    rng : np.random.Generator or None
        Optional local random generator used for weight initialization.
        When supplied, NumPy's global RNG state is not modified.
        When None (default), the global RNG is used (legacy behaviour).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__()
        if not isinstance(in_features, int) or in_features <= 0:
            raise ValueError(f"in_features must be a positive integer, got {in_features}")
        if not isinstance(out_features, int) or out_features <= 0:
            raise ValueError(f"out_features must be a positive integer, got {out_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(kaiming_uniform((in_features, out_features), rng=rng))
        self.bias = Parameter(zeros((out_features,))) if bias else None
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2:
            raise ValueError(f"Linear expects 2D input (batch, features), got shape {x.shape}")
        if x.shape[1] != self.in_features:
            raise ValueError(
                f"Linear input feature dim {x.shape[1]} does not match in_features={self.in_features}"
            )
        self._cache["x"] = x
        out = x @ self.weight.data
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x = self._cache["x"]
        self.weight.grad = x.T @ grad_output
        if self.bias is not None:
            self.bias.grad = np.sum(grad_output, axis=0)
        return grad_output @ self.weight.data.T

    def parameters(self) -> List[Parameter]:
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params

    def state_dict(self) -> Dict[str, np.ndarray]:
        sd = {"weight": self.weight.data.copy()}
        if self.bias is not None:
            sd["bias"] = self.bias.data.copy()
        return sd

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        expected = {"weight"}
        if self.bias is not None:
            expected.add("bias")
        keys = set(state.keys())
        if strict and keys != expected:
            raise ValueError(f"state_dict keys {keys} do not match expected {expected}")
        if "weight" in state:
            if state["weight"].shape != self.weight.data.shape:
                raise ValueError(
                    f"weight shape mismatch: got {state['weight'].shape}, "
                    f"expected {self.weight.data.shape}"
                )
            self.weight.data = np.array(state["weight"], dtype=self.weight.data.dtype, copy=True)
        if self.bias is not None and "bias" in state:
            if state["bias"].shape != self.bias.data.shape:
                raise ValueError(
                    f"bias shape mismatch: got {state['bias'].shape}, "
                    f"expected {self.bias.data.shape}"
                )
            self.bias.data = np.array(state["bias"], dtype=self.bias.data.dtype, copy=True)


class Dropout(Module):
    """
    Inverted Dropout.

    During training each element is kept with probability `p` and scaled by
    1/p so that the expected value is preserved. During evaluation the layer
    is an identity function.

    Parameters
    ----------
    p : float
        Probability of *keeping* a unit (not the drop probability).
        Must satisfy 0 < p <= 1. Default 0.5.
    rng : np.random.Generator or None
        Optional local generator for the Bernoulli mask.
    """

    def __init__(self, p: float = 0.5, rng: Optional[np.random.Generator] = None):
        super().__init__()
        if not (0.0 < p <= 1.0):
            raise ValueError(f"Dropout keep-probability p must be in (0, 1], got {p}")
        self.p = float(p)
        self._rng = rng
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 1.0:
            self._cache["mask"] = None
            return x
        if self._rng is not None:
            mask = self._rng.random(x.shape) < self.p
        else:
            mask = np.random.random(x.shape) < self.p
        mask = mask.astype(x.dtype) / self.p
        self._cache["mask"] = mask
        return x * mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        mask = self._cache.get("mask")
        if mask is None:
            return grad_output
        return grad_output * mask

    def parameters(self) -> List[Parameter]:
        return []

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and state:
            raise ValueError("Dropout has no parameters; state_dict must be empty")


class ReLU(Module):
    def __init__(self):
        super().__init__()
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache["mask"] = (x > 0).astype(x.dtype)
        return x * self._cache["mask"]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self._cache["mask"]

    def parameters(self) -> List[Parameter]:
        return []

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and state:
            raise ValueError("ReLU has no parameters; state_dict must be empty")


class Sigmoid(Module):
    def __init__(self):
        super().__init__()
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, dtype=np.float64 if x.dtype == np.float64 else np.float32)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        self._cache["out"] = out.astype(x.dtype, copy=False)
        return self._cache["out"]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        s = self._cache["out"]
        return grad_output * s * (1.0 - s)

    def parameters(self) -> List[Parameter]:
        return []

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and state:
            raise ValueError("Sigmoid has no parameters; state_dict must be empty")


class Tanh(Module):
    def __init__(self):
        super().__init__()
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.tanh(x)
        self._cache["out"] = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        t = self._cache["out"]
        return grad_output * (1.0 - t ** 2)

    def parameters(self) -> List[Parameter]:
        return []

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and state:
            raise ValueError("Tanh has no parameters; state_dict must be empty")


class Softmax(Module):
    """
    Softmax along the last dimension.

    Forward is numerically stable.
    Backward implements the correct vector-Jacobian product:
        grad_input = s * (grad_output - sum(grad_output * s, axis=-1, keepdims=True))
    """

    def __init__(self):
        super().__init__()
        self._cache: Dict[str, Any] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x_shifted)
        out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        self._cache["out"] = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        s = self._cache["out"]
        sum_term = np.sum(grad_output * s, axis=-1, keepdims=True)
        return s * (grad_output - sum_term)

    def parameters(self) -> List[Parameter]:
        return []

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and state:
            raise ValueError("Softmax has no parameters; state_dict must be empty")


class Sequential(Module):
    def __init__(self, *modules: Module):
        super().__init__()
        if not modules:
            raise ValueError("Sequential requires at least one module")
        self.modules = list(modules)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for m in self.modules:
            x = m(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        for m in reversed(self.modules):
            if hasattr(m, "backward"):
                grad_output = m.backward(grad_output)
        return grad_output

    def parameters(self) -> List[Parameter]:
        params: List[Parameter] = []
        for m in self.modules:
            params.extend(m.parameters())
        return params

    def zero_grad(self):
        for m in self.modules:
            m.zero_grad()

    def train(self):
        self.training = True
        for m in self.modules:
            m.train()

    def eval(self):
        self.training = False
        for m in self.modules:
            m.eval()

    def state_dict(self) -> Dict[str, np.ndarray]:
        sd: Dict[str, np.ndarray] = {}
        for i, m in enumerate(self.modules):
            for k, v in m.state_dict().items():
                sd[f"{i}.{k}"] = v
        return sd

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        buckets: Dict[int, Dict[str, np.ndarray]] = {}
        for key, val in state.items():
            if "." not in key:
                if strict:
                    raise ValueError(f"Unexpected key without module prefix: {key!r}")
                continue
            idx_str, rest = key.split(".", 1)
            try:
                idx = int(idx_str)
            except ValueError:
                if strict:
                    raise ValueError(f"Invalid module index in key: {key!r}")
                continue
            buckets.setdefault(idx, {})[rest] = val

        if strict:
            expected_indices = set(range(len(self.modules)))
            present = set(buckets.keys())
            for i, m in enumerate(self.modules):
                sub = m.state_dict()
                if sub and i not in present:
                    raise ValueError(f"Missing state for module index {i}")
            for i in present:
                if i not in expected_indices:
                    raise ValueError(f"Unexpected module index {i} in state_dict")

        for i, m in enumerate(self.modules):
            if i in buckets:
                m.load_state_dict(buckets[i], strict=strict)
