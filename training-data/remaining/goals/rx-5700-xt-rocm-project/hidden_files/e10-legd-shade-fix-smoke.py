# Smoke harness for the E10 Leg D shade() bounce fix.
# Real torch is NOT available on this VM (checked:
# system python3 and model-render venv both raise
# ModuleNotFoundError for torch). This harness
# therefore registers a minimal numpy-backed
# stand-in module named "torch" in sys.modules and
# executes the child's ACTUAL extracted functions
# (make_rays / intersect_all / occluded / shade /
# render) at 64x48, pre-fix and post-fix.
# The stand-in's __rmul__ raises, for a tuple
# operand, the same TypeError real torch raised in
# job 20261209-203601 (tuple * tensor -> torch tries
# to read the tensor as a sequence-repetition
# index). All other ops are plain numpy float32.
import ast
import pathlib
import sys
import types

import numpy as np

SRC = pathlib.Path.home() / "workspace/joe-link/slow-tier-raytrace.py"


class T:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32) \
            if not isinstance(a, np.ndarray) or a.dtype != np.float32 \
            else a
        # bool arrays must stay bool
        if isinstance(a, np.ndarray) and a.dtype == bool:
            self.a = a

    @property
    def shape(self):
        return self.a.shape

    def _w(self, x):
        return T(x) if isinstance(x, np.ndarray) else x

    def __float__(self):
        return float(self.a.reshape(-1)[0])

    def __neg__(self):
        return T(-self.a)

    def _bin(self, o, f):
        oa = o.a if isinstance(o, T) else o
        return self._w(f(self.a, oa))

    def _rbin(self, o, f):
        if isinstance(o, (tuple, list)):
            raise TypeError(
                "only integer tensors of a single element "
                "can be converted to an index")
        oa = o.a if isinstance(o, T) else o
        return self._w(f(oa, self.a))

    def __add__(self, o): return self._bin(o, lambda a, b: a + b)
    def __radd__(self, o): return self._rbin(o, lambda a, b: a + b)
    def __sub__(self, o): return self._bin(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._rbin(o, lambda a, b: a - b)
    def __mul__(self, o): return self._bin(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._rbin(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._bin(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._rbin(o, lambda a, b: a / b)
    def __pow__(self, o): return self._bin(o, lambda a, b: a ** b)
    def __gt__(self, o): return self._bin(o, lambda a, b: a > b)
    def __lt__(self, o): return self._bin(o, lambda a, b: a < b)
    def __ge__(self, o): return self._bin(o, lambda a, b: a >= b)
    def __le__(self, o): return self._bin(o, lambda a, b: a <= b)
    def __eq__(self, o): return self._bin(o, lambda a, b: a == b)
    def __ne__(self, o): return self._bin(o, lambda a, b: a != b)
    def __and__(self, o): return self._bin(o, lambda a, b: a & b)
    def __or__(self, o): return self._bin(o, lambda a, b: a | b)
    __hash__ = object.__hash__

    def sum(self, dim=-1):
        return T(self.a.sum(axis=dim))

    def unsqueeze(self, dim):
        return T(np.expand_dims(self.a, axis=dim))

    def expand_as(self, other):
        return T(np.array(np.broadcast_to(self.a, other.a.shape),
                          dtype=self.a.dtype))

    def expand(self, *shape):
        tgt = tuple(self.a.shape[i] if s == -1 else s
                    for i, s in enumerate(shape))
        return T(np.array(np.broadcast_to(self.a, tgt),
                          dtype=self.a.dtype))

    def clone(self):
        return T(self.a.copy())

    def any(self):
        return bool(self.a.any())

    def __getitem__(self, key):
        if isinstance(key, T):
            return T(self.a[key.a])
        if isinstance(key, tuple):
            key = tuple(k.a if isinstance(k, T) else k for k in key)
        return T(self.a[key])

    def __setitem__(self, key, value):
        va = value.a if isinstance(value, T) else value
        if isinstance(key, T):
            self.a[key.a] = va
        else:
            self.a[key] = va


def _arr(x):
    return x.a if isinstance(x, T) else x


fake = types.ModuleType("torch")
fake.float32 = np.float32
fake.int64 = np.int64
fake.uint8 = np.uint8
fake.arange = lambda n, dtype=None, device=None: T(
    np.arange(n, dtype=np.float32))
fake.tensor = lambda data, dtype=None, device=None: T(
    np.array(data, dtype=np.float32))
fake.meshgrid = lambda a, b, indexing="ij": tuple(
    T(m) for m in np.meshgrid(a.a, b.a, indexing=indexing))
fake.stack = lambda ts, dim=-1: T(np.stack([t.a for t in ts], axis=dim))
fake.ones_like = lambda t: T(np.ones_like(t.a))
fake.zeros_like = lambda t: T(np.zeros_like(t.a))
fake.zeros = lambda shape, dtype=None, device=None: T(
    np.zeros(shape, dtype=np.float32))
fake.full = lambda shape, v, dtype=None, device=None: T(
    np.full(shape, v, dtype=np.float32))
fake.full_like = lambda t, v: T(np.full_like(t.a, v))
fake.sqrt = lambda t: T(np.sqrt(t.a))
fake.clamp = lambda t, min=None, max=None: T(
    np.clip(t.a, min, max))
fake.where = lambda c, a, b: T(np.where(_arr(c), _arr(a), _arr(b)))
fake.remainder = lambda a, b: T(np.remainder(a.a, b))
fake.floor = lambda t: T(np.floor(t.a))
fake.linalg = types.SimpleNamespace(
    vector_norm=lambda t, dim=-1, keepdim=False: T(
        np.linalg.norm(t.a, axis=dim, keepdims=keepdim)))
sys.modules["torch"] = fake


def load_child(child_src):
    ns = {"__name__": "child_under_test"}
    exec(compile(child_src, "slow_tier_raytrace_child.py", "exec"), ns)
    return ns


def main():
    tree = ast.parse(SRC.read_text())
    child = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and \
                getattr(node.targets[0], "id", None) == "CHILD_CODE":
            child = ast.literal_eval(node.value)
    assert child

    prefix = child.replace("bounced, _bt, _bh = shade(",
                           "bounced = shade(")
    assert prefix != child, "pre-fix reconstruction failed"

    print("== PRE-FIX (reconstructed original line) ==")
    ns = load_child(prefix)
    try:
        ns["render"](64, 48, "cpu", fake)
        print("PRE-FIX: NO ERROR (unexpected!)")
        return 1
    except TypeError as e:
        print("PRE-FIX: TypeError reproduced: %s" % e)

    print("== POST-FIX (file as edited) ==")
    ns = load_child(child)
    colour, t, hit = ns["render"](64, 48, "cpu", fake)
    a = colour.a
    print("POST-FIX: render(64,48) completed; colour shape=%s "
          "finite=%s hit_fraction=%.4f mean=%.6f min=%.4f max=%.4f"
          % (a.shape, bool(np.isfinite(a).all()),
             float(hit.a.mean()), float(a.mean()),
             float(a.min()), float(a.max())))
    assert a.shape == (48, 64, 3) and np.isfinite(a).all()
    # Bounce must actually contribute: same render with
    # MAX_BOUNCE=0 must differ on hit pixels.
    ns["MAX_BOUNCE"] = 0
    c0, _t0, _h0 = ns["render"](64, 48, "cpu", fake)
    d = float(np.abs(a - c0.a).max())
    print("bounce contribution: max |bounce - no-bounce| = %.6f" % d)
    assert d > 1e-3
    print("SMOKE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
