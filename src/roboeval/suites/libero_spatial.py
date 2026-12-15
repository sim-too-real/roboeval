"""LIBERO-Spatial suite adapter.

Wraps the upstream LIBERO benchmark (10 tabletop spatial-reasoning tasks)
as a roboeval ``Suite``. The wrapper deliberately reproduces the canonical
LIBERO eval protocol used by published VLA papers (OpenVLA, SmolVLA, ...)
so numbers from this suite are directly comparable to those in the
literature:

* Per-task canonical initial states from
  ``task_suite.get_task_init_states(task_id)`` (deterministic, indexed by
  episode position within the task — *not* by RNG seed).
* ``num_warmup_steps`` of dummy actions executed inside ``reset()`` to let
  the simulator settle before the policy sees its first observation.
* 256x256 cameras (the resolution the published checkpoints were trained
  on; lower resolutions silently degrade success rates).
* Both ``agentview`` and ``wrist`` images plus the language instruction
  exposed in the observation dict so policy adapters don't need any LIBERO-
  specific knowledge to consume them.

The heavy deps (mujoco, robosuite, libero) are imported lazily so
``roboeval list suites`` works on machines without LIBERO installed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import suppress
from typing import Any

import numpy as np

from roboeval.suites.base import Action, EpisodeSpec, Observation, StepResult, Suite

# Bump whenever observation/init/warmup semantics change. The string is
# embedded in every EvalResult so older results are flagged as a different
# suite revision and not silently mixed.
LIBERO_REVISION = "upstream-main-2024+roboeval-canonical-v1"

# Dummy action used during warmup. Matches the OpenVLA/SmolVLA reference
# eval scripts: zero deltas with gripper open. 7-DoF.
_LIBERO_DUMMY_ACTION: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)


class LiberoSpatialSuite(Suite):
    """LIBERO-Spatial: 10 tabletop manipulation tasks, 7-DoF action."""

    name = "libero-spatial"
    revision = LIBERO_REVISION
    action_dim = 7

    def __init__(
        self,
        max_steps: int = 220,
        camera_height: int = 256,
        camera_width: int = 256,
        episodes_per_task: int = 5,
        num_warmup_steps: int = 10,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_steps = max_steps
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.episodes_per_task = episodes_per_task
        self.num_warmup_steps = num_warmup_steps
        if revision is not None:
            self.revision = revision
        self._env = None
        self._current_bddl: str | None = None
        self._current_language: str = ""
        # Map episode_id -> {bddl_file, task_index, episode_index, language,
        # init_state}. Populated by iter_episodes, consumed by reset.
        self._spec_index: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _import_libero():
        os.environ.setdefault("MUJOCO_GL", "egl")
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        return benchmark, get_libero_path, OffScreenRenderEnv

    @staticmethod
    def _patch_torch_load_for_libero() -> None:
        """LIBERO's ``get_task_init_states`` uses ``torch.load`` without
        ``weights_only=False``. On torch >= 2.6 the default flipped to
        ``True``, which refuses pickled numpy arrays — exactly what the
        ``init_files/*.pruned_init`` checkpoints contain. Force the legacy
        behaviour at import time. Idempotent.
        """
        import torch

        if getattr(torch.load, "_roboeval_patched", False):
            return
        _orig = torch.load

        def _load(*args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs.setdefault("weights_only", False)
            return _orig(*args, **kwargs)

        _load._roboeval_patched = True  # type: ignore[attr-defined]
        torch.load = _load  # type: ignore[assignment]

    def iter_episodes(self, seed: int, n: int | None = None) -> Iterator[EpisodeSpec]:
        benchmark, get_libero_path, _ = self._import_libero()
        self._patch_torch_load_for_libero()
        bm = benchmark.get_benchmark_dict()["libero_spatial"]()
        n_tasks = bm.n_tasks
        bddl_root = get_libero_path("bddl_files")

        if n is None:
            per_task = self.episodes_per_task
            total = per_task * n_tasks
        else:
            total = n
            per_task = max(1, (n + n_tasks - 1) // n_tasks)

        emitted = 0
        for ti in range(n_tasks):
            task = bm.get_task(ti)
            bddl = os.path.join(bddl_root, task.problem_folder, task.bddl_file)
            init_states = bm.get_task_init_states(ti)
            for ei in range(per_task):
                if emitted >= total:
                    return
                # Wrap around if a caller asks for more episodes per task
                # than the benchmark provides canonical inits for.
                init_idx = ei % len(init_states)
                episode_id = f"libero-spatial-t{ti:02d}-e{ei:03d}"
                self._spec_index[episode_id] = {
                    "bddl_file": bddl,
                    "task_index": ti,
                    "episode_index": ei,
                    "language": task.language,
                    "init_state": init_states[init_idx],
                }
                yield EpisodeSpec(
                    episode_id=episode_id,
                    task=task.name,
                    seed=seed + emitted,
                )
                emitted += 1

    def _build_env(self, bddl: str):
        _, _, OffScreenRenderEnv = self._import_libero()
        return OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.camera_height,
            camera_widths=self.camera_width,
        )

    def _decorate(self, raw_obs: Observation, language: str) -> Observation:
        """Attach the language instruction; pass everything else through.

        Policies see the raw LIBERO/robosuite obs dict (``agentview_image``,
        ``robot0_eye_in_hand_image``, ``robot0_eef_pos``, ...) plus a
        ``language`` key. Policies do their own modality selection and
        preprocessing; the suite stays model-agnostic.
        """
        if not isinstance(raw_obs, dict):
            return raw_obs  # safety net; LIBERO always returns a dict
        out = dict(raw_obs)
        out["language"] = language
        return out

    def reset(self, spec: EpisodeSpec) -> Observation:
        meta = self._spec_index.get(spec.episode_id)
        if meta is None:
            raise RuntimeError(
                f"Unknown episode_id {spec.episode_id!r}; "
                "iter_episodes must be called before reset."
            )
        bddl = meta["bddl_file"]
        if self._env is None or self._current_bddl != bddl:
            if self._env is not None:
                with suppress(Exception):
                    self._env.close()
            self._env = self._build_env(bddl)
            self._current_bddl = bddl
        self._current_language = meta["language"]
        # Seed first (affects randomness within the env even when init_state
        # is fixed), then reset, then pin the canonical initial state so the
        # episode is bit-reproducible across runs.
        self._env.seed(int(spec.seed))
        self._env.reset()
        obs = self._env.set_init_state(meta["init_state"])

        # Warmup: simulator drops objects on reset; policies trained on
        # post-settle observations need this. Matches OpenVLA/SmolVLA refs.
        dummy = np.array(_LIBERO_DUMMY_ACTION, dtype=np.float32)
        for _ in range(self.num_warmup_steps):
            obs, _, _, _ = self._env.step(dummy)

        return self._decorate(obs, meta["language"])

    def step(self, action: Action) -> StepResult:
        a = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        obs, reward, done, info = self._env.step(a)
        info_dict = info if isinstance(info, dict) else {}
        success = bool(info_dict.get("success", False)) or (
            bool(done) and float(reward) > 0.0
        )
        return StepResult(
            obs=self._decorate(obs, self._current_language),
            reward=float(reward),
            done=bool(done),
            success=success,
            info=info_dict,
        )

    def close(self) -> None:
        if self._env is not None:
            with suppress(Exception):
                self._env.close()
            self._env = None
