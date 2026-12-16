from collections.abc import Callable, Mapping, Sequence
import dataclasses
import random
import re
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import numpy as np
from xense_client import image_tools

from openpi.models import tokenizer as _tokenizer
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize

DataDict: TypeAlias = at.PyTree
NormStats: TypeAlias = _normalize.NormStats

# Synthetic keys added by `TemporalJitter` to the raw dataset dict. `memory_head` holds the
# pre-window head frames until the repack transform and the policy inputs pick them up; the two
# masks travel unchanged all the way to the model.
HISTORY_MASK_KEY = "history_mask"
MEMORY_HEAD_KEY = "memory_head"
MEMORY_MASK_KEY = "memory_mask"
# Model-facing name of the pre-window head frames, after the policy inputs converted them.
MEMORY_IMAGES_KEY = "memory_images"


T = TypeVar("T")
S = TypeVar("S")


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: at.PyTree[str]

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)
        return jax.tree.map(lambda k: flat_item[k], self.structure)


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    def __call__(self, data: DataDict) -> DataDict:
        if self.prompt is not None and "prompt" not in data:
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int

    def __call__(self, data: DataDict) -> DataDict:
        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        if (memory_images := data.get(MEMORY_IMAGES_KEY)) is not None:
            data[MEMORY_IMAGES_KEY] = image_tools.resize_with_pad(memory_images, self.height, self.width)
        return data


def temporal_frame_offsets(
    *,
    hist_interval: int,
    hist_horizon: int,
    jitter_range: Sequence[int] = (),
    enable_jitter: bool = False,
    memory_history: int = 0,
) -> tuple[list[int], list[int]]:
    """Frame offsets to request from the dataset: (memory frames, window), oldest first.

    Without jitter the window is exactly the units to train on, e.g. `[-10, -5, 0]` for three
    units five frames apart. With jitter every gap can shrink or grow by up to the largest offset
    in `jitter_range`, so the window reaches back far enough that any drawn unit lands inside it
    and nothing has to be clipped. The memory frames are sparse and strictly older than the
    oldest frame the window can select, so the dataset never returns a dense history decode.
    """
    if hist_interval < 1 or hist_horizon < 1 or memory_history < 0:
        raise ValueError(
            f"Need hist_interval >= 1, hist_horizon >= 1 and memory_history >= 0, got "
            f"{hist_interval=}, {hist_horizon=}, {memory_history=}."
        )

    if enable_jitter:
        if not jitter_range or max(jitter_range) >= hist_interval:
            raise ValueError("jitter_range must be nonempty and every jittered frame gap must be positive.")
        max_gap = hist_interval - min(jitter_range)
        window = list(range(-(hist_horizon - 1) * max_gap, 1))
    else:
        window = [-(hist_horizon - 1 - unit) * hist_interval for unit in range(hist_horizon)]

    if not memory_history:
        return [], window

    memory = [window[0] - (memory_history - index) * hist_interval for index in range(memory_history)]
    return memory, window


@dataclasses.dataclass(frozen=True)
class TemporalJitter(DataTransformFn):
    """Cut every history key with one shared index set, and split off the pre-window memory.

    The newest unit is always the current frame. Each older gap is `hist_interval` apart, plus
    its own offset drawn from `jitter_range` when jitter is enabled. The offsets are drawn once
    per sample and reused for every key, so the camera views and the robot state of a unit
    always come from the same dataset frame.

    `memory_key` must be one of `hist_sequence_keys` and carries `memory_history` extra frames
    in front of the window. They are moved to `memory_head` and never enter the window. Every
    key is cut by looking its unit offsets up in the requested window, so a unit can neither be
    clipped at the array start nor reach into the pre-window memory frames; an offset the window
    does not contain is an error rather than a silent substitution.
    Units that the dataset padded at an episode boundary are masked out through `{key}_is_pad`.
    """

    jitter_range: Sequence[int]
    hist_interval: int
    hist_horizon: int
    hist_sequence_keys: Sequence[str]
    enable_jitter: bool
    memory_key: str | None = None
    memory_history: int = 0

    def __post_init__(self):
        if self.memory_history and self.memory_key not in self.hist_sequence_keys:
            raise ValueError(
                f"memory_history={self.memory_history} needs memory_key to be one of "
                f"hist_sequence_keys={tuple(self.hist_sequence_keys)}, got {self.memory_key!r}."
            )

    def _unit_offsets(self) -> list[int]:
        """Offsets of the selected units relative to the current frame, oldest first."""
        offsets = [random.choice(self.jitter_range) if self.enable_jitter else 0 for _ in range(self.hist_horizon - 1)]
        index = 0
        selected = [index]
        for offset in offsets:
            index = index - self.hist_interval + offset
            selected.append(index)
        return selected[::-1]

    def __call__(self, data: DataDict) -> DataDict:
        memory_offsets, window_offsets = temporal_frame_offsets(
            hist_interval=self.hist_interval,
            hist_horizon=self.hist_horizon,
            jitter_range=self.jitter_range,
            enable_jitter=self.enable_jitter,
            memory_history=self.memory_history,
        )
        unit_offsets = self._unit_offsets()
        positions = {offset: position for position, offset in enumerate(window_offsets)}
        history_mask = None

        for key in self.hist_sequence_keys:
            frames = data[key]
            is_memory_key = key == self.memory_key and self.memory_history > 0
            memory_length = len(memory_offsets) if is_memory_key else 0
            expected = memory_length + len(window_offsets)
            if frames.shape[0] != expected:
                raise ValueError(
                    f"History key {key!r} has {frames.shape[0]} frames, expected {expected} "
                    f"({memory_length} memory + {len(window_offsets)} window)."
                )
            pad = _pad_flags(data, key)

            if is_memory_key:
                data[MEMORY_HEAD_KEY] = np.asarray(frames[:memory_length])
                data[MEMORY_MASK_KEY] = ~pad[:memory_length]

            # The window ends at the current frame, so an offset names its frame exactly.
            indices = [memory_length + positions[offset] for offset in unit_offsets]
            data[key] = np.stack([frames[index] for index in indices], axis=0)

            mask = ~pad[indices]
            if history_mask is None:
                history_mask = mask
            elif not np.array_equal(history_mask, mask):
                raise ValueError(f"History key {key!r} disagrees with the other keys on which units are padded.")

        if history_mask is not None:
            data[HISTORY_MASK_KEY] = history_mask
        return data


def _pad_flags(data: DataDict, key: str) -> np.ndarray:
    """Padded-unit flags the dataset emits next to a delta-timestamped key.

    Failing loudly is deliberate: without the flags, frames clamped to the episode boundary
    would be trained on as if they were real observations of that unit.
    """
    if (pad := data.get(f"{key}_is_pad")) is None:
        raise ValueError(f"History key {key!r} has no {key}_is_pad flags, so padded units cannot be masked.")
    return np.asarray(pad, dtype=bool)


def _newest_state(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Drop the history axis of a state, keeping the newest frame.

    Actions are `[action_horizon, dim]` for one sample and `[batch, action_horizon, dim]` for a
    batch, while the state is `[dim]` / `[batch, dim]` without history and `[units, dim]` /
    `[batch, units, dim]` with it. Matching ranks therefore mean the state carries a time axis.
    """
    state = np.asarray(state)
    if state.ndim == np.asarray(actions).ndim:
        return state[..., -1, :]
    return state


@dataclasses.dataclass(frozen=True)
class SubsampleActions(DataTransformFn):
    stride: int

    def __call__(self, data: DataDict) -> DataDict:
        data["actions"] = data["actions"][:: self.stride]
        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, _newest_state(state, actions)[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] += np.expand_dims(np.where(mask, _newest_state(state, actions)[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        if state is not None and np.asarray(state).ndim > 1:
            # One prompt per history unit, each carrying its own frame's state. Only the newest
            # state is left for the model, which takes a single state vector.
            frames = np.asarray(state)
            tokenized = [self.tokenizer.tokenize(prompt, frames[index]) for index in range(frames.shape[0])]
            return {
                **data,
                "state": frames[-1],
                "tokenized_prompt": np.stack([tokens for tokens, _ in tokenized], axis=0),
                "tokenized_prompt_mask": np.stack([mask for _, mask in tokenized], axis=0),
            }

        # Pi0 uses a continuous state token for the latest frame only.
        if state is None and HISTORY_MASK_KEY in data and np.ndim(data.get("state")) == 2:
            data["state"] = data["state"][-1]
        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


@dataclasses.dataclass(frozen=True)
class TokenizeFASTInputs(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if not isinstance(prompt, str):
            prompt = prompt.item()

        state, actions = data["state"], data.get("actions")
        tokens, token_mask, ar_mask, loss_mask = self.tokenizer.tokenize(prompt, state, actions)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "token_ar_mask": ar_mask,
            "token_loss_mask": loss_mask,
        }


@dataclasses.dataclass(frozen=True)
class ExtractFASTActions(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer
    action_horizon: int
    action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data:
            return data
        # Model outputs are saved in "actions", but for FAST models they represent tokens.
        tokens = data.pop("actions")
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), self.action_horizon, self.action_dim)
        return {
            **data,
            "actions": actions,
        }


@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")


def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")


def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    """Transform the structure of a nested dictionary using a set of patterns.

    The transformation is defined using the `patterns` dictionary. The keys are the
    input keys that should be matched and the values are the new names inside the output
    dictionary. If the value is None, the input key is removed.

    Both keys and values should represent flattened paths using '/' as the separator.
    Keys can be regular expressions and values can include backreferences to the
    matched groups (see `re.sub` for more details). Note that the regular expression
    must match the entire key.

    The order inside the `patterns` dictionary is important. Only the first pattern that
    matches the input key will be used.

    See unit tests for more examples.

    Args:
        patterns: A mapping from old keys to new keys.
        tree: The nested dictionary to transform.

    Returns:
        The transformed nested dictionary.
    """
    data = flatten_dict(tree)

    # Compile the patterns.
    compiled = {re.compile(k): v for k, v in patterns.items()}

    output = {}
    for k in data:
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # Use the original key if no match is found.
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # Validate the output structure to make sure that it can be unflattened.
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * dim)
        else:
            result.extend([False] * (-dim))
    return tuple(result)


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
