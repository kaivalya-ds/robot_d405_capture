"""The contract every method in the lab implements.

Three problems, three interfaces, and no method may implement more than its own:

    acquire   compile(cad) -> CompiledModel
              detect(frame, compiled) -> [CoarsePose]
    refine    refine(frame, cad, T_init) -> PoseMeasurement
    estimate  predict(t) / update(measurement) / query(t)

There is deliberately NO `track()` on any acquisition or refinement method.
Tracking is ESKF-predict -> shared refine -> ESKF-correct, so a method that
implemented its own would be smuggling in a filter and would no longer be
comparable with one that did not.

THE CURRENT FRAME RULE. Every measurement is supported by the one frame it is
stamped with. A previous pose may SEED an optimisation -- that is what T_init
is for -- but no method may average depth, IR or poses across frames. Frame
carries one capture and there is no API for handing a method two.

A pose is not an answer on its own. It is `T describing the object at
camera_timestamp_ns`, which is why the timestamps are on Frame from the start
rather than bolted on when the object begins to move.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Frame:
    """One synchronized camera observation. The lab's only sensor primitive.

    depth      (H, W) float64 metres in the DEPTH optical frame, NaN where the
               sensor returned nothing. Never 0.0 -- 0.0 is a legal depth in a
               subtraction and silently becomes a 450 mm error.
    ir_left    (H, W) uint8. On the D435I the depth->IR1 extrinsic is exactly
               identity, so T_depth_ir is identity HERE -- recorded rather than
               assumed, because it is a per-device hardware claim.
    ir_right   (H, W) uint8, the other half of the rectified stereo pair.

    Estimators in this lab use three signals -- depth geometry, left IR, right
    IR -- so none of the three may be optional at the abstraction level, even
    when a particular method reads only one.
    """

    frame_number: int
    camera_timestamp_ns: int
    host_recv_ns: int

    depth: np.ndarray
    ir_left: np.ndarray
    ir_right: np.ndarray

    depth_intr: dict
    ir_intr: dict
    T_depth_ir: np.ndarray = field(default_factory=lambda: np.eye(4))
    baseline_m: float = 0.0
    # Factory-calibrated mapping from a point in the depth optical frame into
    # the color optical frame. None means the capture predates this field and
    # must not be combined with a color-frame hand-eye for robot motion.
    T_depth_color: np.ndarray | None = None

    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def shape(self):
        return self.depth.shape

    @property
    def intr(self):
        """Shorthand for the depth intrinsics, which IS the pose frame."""
        return self.depth_intr

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def xyz(self):
        """(H, W, 3) depth-frame points. NaN where depth is NaN."""
        from . import imaging
        return self._memo("xyz", lambda: imaging.deproject(self.depth, self.depth_intr))

    def points(self):
        """(N, 3) valid points only, for the methods that want a cloud."""
        def build():
            p = self.xyz().reshape(-1, 3)
            return np.ascontiguousarray(p[np.isfinite(p[:, 2])])
        return self._memo("points", build)

    def normals(self):
        """(H, W, 3) organized unit normals facing the camera. NaN where absent."""
        from . import imaging
        return self._memo("normals", lambda: imaging.organized_normals(self.xyz()))

    def depth_edges(self):
        from . import imaging
        return self._memo("edges", lambda: imaging.depth_edges(self.depth))

    def valid(self):
        return np.isfinite(self.depth)

    def has_ir(self):
        return self.ir_left is not None and self.ir_right is not None

    def summary(self):
        v = int(np.isfinite(self.depth).sum())
        return (f"frame {self.frame_number} {self.shape[1]}x{self.shape[0]} "
                f"fill {100.0 * v / self.depth.size:.1f}% "
                f"ir {'yes' if self.has_ir() else 'NO'}")


@dataclass
class CompiledModel:
    """What an acquisition method derives from the CAD, offline.

    Carried as a type rather than a bare dict so the offline-vs-online trade is
    measurable rather than anecdotal. That trade is the whole reason to prefer
    view templates over runtime pair voting: 92 s of compile for a 45 ms acquire
    is an excellent deal for a CAD that is known days in advance, and nothing in
    the code says so unless these numbers are recorded.
    """

    method: str
    cad_hash: str
    payload: object = None
    compile_ms: float = 0.0
    size_bytes: int = 0
    note: str = ""

    def describe(self):
        return (f"{self.method:<22s} compile {self.compile_ms / 1000.0:7.1f} s  "
                f"size {self.size_bytes / 1e6:7.2f} MB  {self.note}")


@dataclass
class CoarsePose:
    """What an acquisition method may return: a pose and its own ranking.

    Deliberately NOT a measurement. `score` orders this method's hypotheses
    against each other and is NOT comparable across methods -- the shared
    verifier fills in `confidence`, and only that one is.

    An acquisition method is judged by whether this lands inside the refiner's
    convergence basin, not by its own pose error. 7 deg / 13 mm is a success if
    the basin is 15 deg / 20 mm.
    """

    T: np.ndarray
    score: float = 0.0
    confidence: float = 0.0
    cover: float = 0.0
    boundary: float = 0.0
    method: str = ""
    ms: float = 0.0

    def copy(self):
        return CoarsePose(self.T.copy(), self.score, self.confidence,
                          self.cover, self.boundary, self.method, self.ms)


@dataclass
class PoseMeasurement:
    """What a refiner returns: a pose stamped with the frame that supports it.

    `converged` says the optimiser stopped moving. `supported` says the frame
    actually constrained it -- enough usable pixels, no bail-out. A pose can be
    converged and unsupported, and that one must never reach the robot.
    """

    T: np.ndarray
    frame_number: int = 0
    camera_timestamp_ns: int = 0
    host_recv_ns: int = 0
    converged: bool = False
    supported: bool = False
    residual: float = float("nan")
    pixels: int = 0
    iterations: int = 0
    step_mm: float = float("nan")
    step_deg: float = float("nan")
    method: str = ""
    ms: float = 0.0
    reason: str = ""

    @classmethod
    def stamp(cls, T, frame, method, **kw):
        return cls(T=T, frame_number=frame.frame_number,
                   camera_timestamp_ns=frame.camera_timestamp_ns,
                   host_recv_ns=frame.host_recv_ns, method=method, **kw)

    @classmethod
    def unsupported(cls, T, frame, method, reason, ms=0.0):
        return cls.stamp(T, frame, method, converged=False, supported=False,
                         reason=reason, ms=ms)


class Method:
    """Registry entry.

    `gate` set means the method is not runnable and says exactly what it is
    waiting on. A gated method raises when loaded rather than returning a stub
    result, because a stub that silently returns identity is indistinguishable
    from a method that failed, and both would land in the leaderboard.
    """

    def __init__(self, name, kind, module, summary, gate=None):
        self.name = name
        self.kind = kind            # "acquire" | "refine" | "estimate"
        self.module = module
        self.summary = summary
        self.gate = gate

    @property
    def available(self):
        return self.gate is None

    def load(self):
        if self.gate:
            raise RuntimeError(f"{self.name} is gated: {self.gate}")
        import importlib
        return importlib.import_module(self.module)

    def __repr__(self):
        return f"<{self.kind} {self.name}{'' if self.available else ' GATED'}>"

