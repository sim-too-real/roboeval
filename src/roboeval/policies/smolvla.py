"""SmolVLA policy adapter — canonical "VLA on LIBERO" template.

SmolVLA (HuggingFace, ~450M params) is a small vision-language-action
model. The official LIBERO-finetuned checkpoint is
``HuggingFaceVLA/smolvla_libero``; the base pretraining checkpoint is
``lerobot/smolvla_base``.

This adapter is intentionally written to be the reference example future
VLA adapters copy. The contract is:

* The suite supplies a raw LIBERO/robosuite observation dict augmented
  with a ``language`` key. The suite knows nothing about which model is
  being evaluated.
* This adapter does *all* model-specific preprocessing (image rotation
  to match training data, state assembly, gripper post-processing).
* ``act()`` returns a 7-DoF float32 numpy array consumable directly by
  ``LiberoSpatialSuite.step``.

Reference eval script (community-validated, ~72% on libero_spatial):
https://github.com/huggingface/lerobot/issues/1316#issuecomment-3074596
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from roboeval.policies.base import Action, Observation, Policy

# Default checkpoint: the official LIBERO-finetuned SmolVLA released by
# the HuggingFaceVLA team. Override via constructor for other variants.
DEFAULT_MODEL_ID = "HuggingFaceVLA/smolvla_libero"


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert (x, y, z, w) quaternion to axis-angle (3-vec).

    Copied verbatim from robosuite (eafb81f) and the published SmolVLA
    LIBERO eval script. Re-implementing here avoids a robosuite import
    just for one helper.
    """
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


class SmolVLAPolicy(Policy):
    """SmolVLA loaded from HuggingFace via the lerobot package.

    Parameters
    ----------
    model_id : str
        HF repo id or local path of the SmolVLA checkpoint.
    device : str
        torch device, e.g. ``"cuda"`` or ``"cpu"``.
    revision : str | None
        Optional HF revision (commit sha / tag) to pin. Used both for the
        snapshot download and reflected in ``Policy.revision``.
    """

    name = "smolvla"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        revision: str | None = None,
        n_action_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_id = model_id
        self.device = device
        # ``revision`` is the only piece of provenance we can pin
        # without loading the model. Keep it user-overridable; the
        # loader below will tighten it once the model is materialised.
        self.revision = revision or model_id
        # ``n_action_steps`` controls open-loop horizon. ``None`` keeps
        # the checkpoint default (1 for ``smolvla_libero`` — what the
        # paper authors used). Set to e.g. 50 (= chunk_size) for ~50x
        # faster wallclock at a small accuracy cost.
        self.n_action_steps = n_action_steps
        self._model: Any = None

    # ----- lifecycle ------------------------------------------------------

    def load(self) -> None:
        # Imported lazily so ``roboeval list policies`` works on machines
        # without torch / lerobot installed.
        import torch
        from lerobot.common.policies.smolvla.modeling_smolvla import (
            SmolVLAPolicy as _HFSmolVLAPolicy,
        )

        self._torch = torch
        kwargs: dict[str, Any] = {}
        # Only forward ``revision`` to from_pretrained when the user
        # actually pinned one — otherwise pass nothing so HF resolves
        # the default branch.
        if self.revision and self.revision != self.model_id:
            kwargs["revision"] = self.revision
        model = _HFSmolVLAPolicy.from_pretrained(self.model_id, **kwargs)
        self._inject_normalization_stats(model, **kwargs)
        self._configure_action_horizon(model)
        model.to(self.device)
        model.eval()
        self._model = model
        # Reflect the resolved revision in ``Policy.revision`` so it
        # lands in the EvalResult manifest.
        resolved = getattr(model, "_commit_hash", None)
        if resolved:
            self.revision = f"{self.model_id}@{resolved}"
        elif self.revision == self.model_id:
            self.revision = self.model_id

    def _configure_action_horizon(self, model: Any) -> None:
        """Honour ``self.n_action_steps`` (or the checkpoint default).

        ``HuggingFaceVLA/smolvla_libero`` ships with ``n_action_steps=1``
        — the model re-plans every env step. That is also what the
        SmolVLA paper authors used for their LIBERO numbers (see
        https://github.com/huggingface/lerobot/issues/2354). It is the
        accuracy-optimal setting at the cost of running the full VLA
        forward (~460 ms on a 5090) every step.

        Setting ``n_action_steps`` to the model's ``chunk_size`` is the
        speed-optimal setting — ~50× faster wallclock — but commits the
        rollout to the predicted plan for the whole chunk and tends to
        cost a few points of success rate on LIBERO. The user picks the
        trade-off via the ``n_action_steps`` constructor arg; ``None``
        means "use whatever the checkpoint shipped with".
        """
        cfg = model.config
        if self.n_action_steps is not None:
            n = int(self.n_action_steps)
            chunk = int(getattr(cfg, "chunk_size", n) or n)
            cfg.n_action_steps = max(1, min(n, chunk))
            model.reset()  # rebuild the action deque with the new maxlen

    def _inject_normalization_stats(self, model: Any, **download_kwargs: Any) -> None:
        """Load the (un)normalizer stats published alongside the checkpoint
        and copy them into the model's normalize buffers.

        The ``HuggingFaceVLA/smolvla_libero`` checkpoint stores its dataset
        statistics in two side-car safetensors files (the new lerobot
        preprocessor/postprocessor format) rather than baked into
        ``model.safetensors``. Older lerobot releases (including the commit
        we pin) instantiate the ``Normalize`` / ``Unnormalize`` modules
        with sentinel ``inf`` buffers and never see those side-cars,
        so inference asserts on first forward pass. We patch around that
        here.
        """
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        from safetensors import safe_open
        torch = self._torch

        files = (
            "policy_preprocessor_step_5_normalizer_processor.safetensors",
            "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
        )
        stats: dict[str, Any] = {}
        for fn in files:
            try:
                local = hf_hub_download(self.model_id, fn, **download_kwargs)
            except EntryNotFoundError:
                continue
            with safe_open(local, framework="pt") as f:
                tensor_names = f.keys()
                for k in tensor_names:
                    stats[k] = f.get_tensor(k)
        if not stats:
            return

        def _assign(module: Any, feature: str, kind: str) -> None:
            buf_name = "buffer_" + feature.replace(".", "_")
            buf = getattr(module, buf_name, None)
            if buf is None:
                return
            tensor_key = f"{feature}.{kind}"
            if tensor_key not in stats:
                return
            with torch.no_grad():
                buf[kind].data.copy_(stats[tensor_key].to(buf[kind].device, dtype=buf[kind].dtype))

        targets = (
            (getattr(model, "normalize_inputs", None), "observation.state"),
            (getattr(model, "normalize_targets", None), "action"),
            (getattr(model, "unnormalize_outputs", None), "action"),
        )
        for module, feature in targets:
            if module is None:
                continue
            _assign(module, feature, "mean")
            _assign(module, feature, "std")

    def reset(self, episode_seed: int) -> None:
        # SmolVLA buffers an action chunk internally; ``reset()`` clears
        # it so the next ``select_action`` triggers a fresh inference.
        # ``episode_seed`` is unused — the model is deterministic given
        # its observation sequence and we don't add any external noise.
        del episode_seed
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()

    # ----- inference ------------------------------------------------------

    @staticmethod
    def _prep_image(img: np.ndarray) -> np.ndarray:
        """LIBERO renders the agentview/wrist cameras upside-down relative
        to the orientation the SmolVLA datasets were recorded in. The
        canonical fix used by every published eval script is a 180° rotate
        (``[::-1, ::-1]``) before normalising to ``[0, 1]`` float32.
        """
        return np.ascontiguousarray(img[::-1, ::-1])

    def _build_observation(self, obs: Observation) -> dict[str, Any]:
        torch = self._torch
        agent = self._prep_image(obs["agentview_image"]).astype(np.float32) / 255.0
        wrist = self._prep_image(obs["robot0_eye_in_hand_image"]).astype(np.float32) / 255.0

        state = np.concatenate(
            (
                np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
                _quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
                np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
            )
        )

        def _to_chw_batch(arr: np.ndarray):
            t = torch.from_numpy(arr).permute(2, 0, 1).to(torch.float32)
            return t.unsqueeze(0).to(self.device)

        return {
            "observation.images.image": _to_chw_batch(agent),
            "observation.images.image2": _to_chw_batch(wrist),
            "observation.state": torch.from_numpy(state)
            .to(torch.float32)
            .unsqueeze(0)
            .to(self.device),
            "task": obs.get("language", ""),
        }

    @staticmethod
    def _postprocess_action(action: np.ndarray) -> np.ndarray:
        """Clip the 7-DoF action to the LIBERO-valid range.

        SmolVLA emits actions already in the LIBERO convention
        (``[-1, +1]`` per dim, gripper ``-1=open``, ``+1=close``) because
        the published ``smolvla_libero`` checkpoint was finetuned on the
        ``lerobot_libero`` dataset which preserves that convention. No
        gripper remap is necessary; we only clip to guard against the
        occasional out-of-range sample.
        """
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

    def act(self, obs: Observation) -> Action:
        if self._model is None:
            raise RuntimeError("SmolVLAPolicy.load() must be called before act().")
        torch = self._torch
        model_obs = self._build_observation(obs)
        with torch.inference_mode():
            action_tensor = self._model.select_action(model_obs)
        action = action_tensor.detach().to("cpu").numpy()
        if action.ndim == 2:
            action = action[0]
        return self._postprocess_action(action)
