"""Append a forward-04 Flexiv recording to an XTac-UMI dataset.

The output is one LeRobot v3 dataset. The UMI episodes keep their original indices,
followed by the robot episodes. Both sources must record the same task at the same fps.

By default, use the output of ``rebase_umi_dataset``. Both sources already use Flexiv TCP
axes, so only the robot feature order changes.

With ``--chunk-relative``, use a raw UMI recording marked ``mirrored-v1`` in the top-level
``tcp_frame_convention`` of ``meta/info.json``. Keep the first 20 hand dimensions and rotate
the robot TCP axes into the recording convention. This assumes coincident TCP origins on
forward-04. All poses stay absolute on disk. The training transform computes relative
poses within each episode. Use ``--task-prompt`` only for two descriptions of the same task.

The two sources order the same 20 state/action dims differently::

    UMI    [left_tcp(9), left_gripper.pos, right_tcp(9), right_gripper.pos]
    robot  [left_tcp(9), right_tcp(9), left_gripper.pos, right_gripper.pos]

Both training configs use the UMI order. Robot dimensions are matched by feature name
in ``meta/info.json``.

Only what training reads is kept: ``observation.state``, ``action``, the index, timestamp
and task columns, and the two wrist cameras. Statistics of state and action are rebuilt
from the merged values, per episode and in ``meta/stats.json``.

Source videos are hard-linked. The UMI files keep their names, and the robot files get
the file indices after them. Real video references keep their original from/to timestamps.
With ``--head-camera-key``, the robot head camera is included. UMI episodes without a head
camera at that key share one black video and have ``observation.head_valid`` set to false.
Use ``--umi-head-camera-key observation.images.head_left`` to select a UMI stream explicitly.
Its episode references and videos are linked under ``--head-camera-key``, and each source's
head video is validated against its own metadata, allowing mixed resolutions and formats.

``meta/info.json`` declares one shape per camera, using the UMI wrist shapes and the
robot head shape. LeRobot decodes each file at its original resolution, and the training
transforms resize every frame to the model's input size. ``meta/merge.json`` records the
shapes of both sources along with the episode ranges, dim order and linked files.

    python -m examples.xtac_umi_bi_flexiv_rizon4_rt.merge_robot_dataset \\
        --umi-repo-id Xense/xtac-umi-g1-pick-place-261119-fwd04 \\
        --robot-repo-id Xense/pick-place-1119 \\
        --dst-repo-id Xense/xtac-umi-g1-pick-place-261119-fwd04-plus-real-1119
"""

import dataclasses
from fractions import Fraction
import json
import logging
import os
import pathlib
import shutil
import tempfile

import numpy as np
import pandas as pd
import tyro

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase

logger = logging.getLogger(__name__)

VECTOR_KEYS = ("observation.state", "action")
VIDEO_KEYS = ("observation.images.left_wrist", "observation.images.right_wrist")
HEAD_VALID_KEY = "observation.head_valid"
FRAME_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
VIDEO_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
HEAD_TIMESTAMP_TOLERANCE_S = 1e-4  # LeRobot's default decoding tolerance.
TCP_AXES = ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6")
UMI_NAMES = [
    *(f"left_tcp.{axis}" for axis in TCP_AXES),
    "left_gripper.pos",
    *(f"right_tcp.{axis}" for axis in TCP_AXES),
    "right_gripper.pos",
]
# Raw recordings declare this in meta/info.json; chunk-relative merging needs it.
CHUNK_RELATIVE_CONVENTION = "mirrored-v1"
# rebase_umi_dataset.py writes this; its poses are already in the arm frame.
REBASE_PROVENANCE = pathlib.Path("meta/rebase.json")


@dataclasses.dataclass
class Args:
    # Rebased 20D dataset by default, or raw 20D/29D/41D UMI for --chunk-relative.
    umi_repo_id: str = "Xense/xtac-umi-g1-pick-place-261119-fwd04"
    # Real bimanual Flexiv recording of the same task.
    robot_repo_id: str = "Xense/pick-place-1119"
    dst_repo_id: str = "Xense/xtac-umi-g1-pick-place-261119-fwd04-plus-real-1119"
    # Dataset root containing org/name dirs; defaults to $HF_LEROBOT_HOME (~/.cache/huggingface/lerobot).
    lerobot_home: pathlib.Path | None = None
    overwrite: bool = False
    # Robot head video feature and merged output key, e.g. observation.images.head.
    head_camera_key: str | None = None
    # Explicit UMI head video feature. Validates its format independently of the robot's.
    umi_head_camera_key: str | None = None
    # Merge a raw mirrored-v1 UMI recording with forward-04 robot data for chunk-relative
    # training: the robot's TCP orientations are converted into the recording's gripper axes.
    # Assumes the forward-04 arm pair with coincident TCP origins.
    chunk_relative: bool = False
    # One prompt for both sources (chunk_relative only); each source must have exactly one task.
    task_prompt: str | None = None


@dataclasses.dataclass
class Source:
    root: pathlib.Path
    info: dict
    data: pd.DataFrame
    episodes: pd.DataFrame
    tasks: dict[str, int]


def _read_parquets(directory: pathlib.Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted(directory.rglob("*.parquet"))], ignore_index=True)


def load_source(root: pathlib.Path) -> Source:
    """Read one dataset; its frames are sorted by episode and frame, its episodes by index."""
    info = json.loads((root / "meta/info.json").read_text())
    data = _read_parquets(root / "data").sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    episodes = _read_parquets(root / "meta/episodes").sort_values("episode_index").reset_index(drop=True)
    # The episode offsets below need episodes 0..N-1 whose lengths match the frames.
    grouped_frames = data.groupby("episode_index", sort=False)
    frames_per_episode = grouped_frames.size()
    if (
        episodes["episode_index"].tolist() != list(range(len(episodes)))
        or frames_per_episode.index.tolist() != list(range(len(episodes)))
        or frames_per_episode.tolist() != episodes["length"].tolist()
    ):
        raise SystemExit(f"{root}: the frames in data/ do not match meta/episodes (expected episodes 0..N-1)")
    if not np.array_equal(data["index"], np.arange(len(data))) or not np.array_equal(
        data["frame_index"], grouped_frames.cumcount()
    ):
        raise SystemExit(f"{root}: index or frame_index is not contiguous")
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    task_index = {str(task): int(index) for task, index in tasks["task_index"].items()}
    return Source(root, info, data, episodes, task_index)


def dim_order(umi_names: list[str], robot_names: list[str]) -> list[int]:
    """For each dim of the UMI layout, the index of the robot dim with the same name."""
    if umi_names != UMI_NAMES:
        raise SystemExit(f"The UMI dataset is not in the 20D per-side-grouped layout: {umi_names}")
    if sorted(umi_names) != sorted(robot_names):
        raise SystemExit(f"The feature names differ.\n  UMI:   {umi_names}\n  robot: {robot_names}")
    return [robot_names.index(name) for name in umi_names]


def video_files(episodes: pd.DataFrame, key: str) -> list[tuple[int, int]]:
    """The (chunk_index, file_index) of every video file the episodes point at, sorted."""
    columns = episodes[[f"videos/{key}/chunk_index", f"videos/{key}/file_index"]]
    return sorted({(int(chunk), int(file)) for chunk, file in columns.itertuples(index=False)})


def _video_path(info: dict, key: str, chunk: int, file: int) -> str:
    name = info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
    path = pathlib.Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise SystemExit(f"Video path must be relative to the dataset: {name}")
    return name


@dataclasses.dataclass(frozen=True)
class _HeadVideoSpec:
    height: int
    width: int
    fps: Fraction
    codec: str
    # Sources can use different pixel formats for the same codec. Synthetic video uses the robot's format.
    pixel_format: str = dataclasses.field(compare=False)


def _head_video_spec(source: Source, key: str, expected: _HeadVideoSpec | None = None) -> _HeadVideoSpec:
    import av

    feature = source.info["features"].get(key)
    if not feature or feature.get("dtype") != "video":
        raise SystemExit(f"{source.root}: head camera {key!r} must be declared as a video feature")
    columns = [f"videos/{key}/{field}" for field in VIDEO_FIELDS]
    if missing := [column for column in columns if column not in source.episodes]:
        raise SystemExit(f"{source.root}: missing head video episode columns: {missing}")
    references = source.episodes[columns]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in references.dtypes):
        raise SystemExit(f"{source.root}: head video references for {key!r} must be numeric")
    values = references.to_numpy(dtype=np.float64, na_value=np.nan)
    indices, starts, ends = values[:, :2], values[:, 2], values[:, 3]
    if not np.isfinite(values).all() or (indices < 0).any() or (np.floor(indices) != indices).any():
        raise SystemExit(f"{source.root}: head video references for {key!r} require valid file indices and timestamps")
    if (starts < 0).any() or (ends <= starts).any():
        raise SystemExit(f"{source.root}: head video references for {key!r} require 0 <= from_timestamp < to_timestamp")

    first_spec = expected
    files = video_files(source.episodes, key)
    if not files:
        raise SystemExit(f"{source.root}: no head video files referenced for {key!r}")
    for chunk, file in files:
        path = source.root / _video_path(source.info, key, chunk, file)
        if not path.is_file():
            raise SystemExit(f"Missing head video file: {path}")
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                spec = _HeadVideoSpec(
                    stream.height, stream.width, stream.base_rate, stream.codec.canonical_name, stream.pix_fmt
                )
                channels = len(stream.format.components)
        except (av.error.FFmpegError, IndexError, AttributeError) as error:
            raise SystemExit(f"Cannot read head video stream in {path}: {error}") from error
        if feature.get("shape") != [spec.height, spec.width, channels] or channels != 3:
            raise SystemExit(
                f"{path}: head video shape {[spec.height, spec.width, channels]} must match the declared "
                f"RGB shape {feature.get('shape')}"
            )
        if spec.fps != source.info["fps"]:
            raise SystemExit(f"{path}: head video fps {spec.fps} differs from dataset fps {source.info['fps']}")
        actual = {
            "video.height": spec.height,
            "video.width": spec.width,
            "video.fps": spec.fps,
            "video.codec": spec.codec,
            "video.pix_fmt": spec.pixel_format,
            "video.channels": channels,
        }
        declared = feature.get("info") or {}
        for field, value in actual.items():
            if field not in declared or declared[field] == value:
                continue
            # FFmpeg reports full-range YUV420P as yuvj420p. The declared layout is still 4:2:0.
            if field == "video.pix_fmt" and (declared[field], value) == ("yuv420p", "yuvj420p"):
                continue
            raise SystemExit(f"{path}: head video {field} is {value}, declared {declared[field]}")
        if first_spec is None:
            first_spec = spec
        if spec != first_spec:
            raise SystemExit(f"{path}: incompatible head video (H/W, fps or codec): {spec}; expected {first_spec}")
    return first_spec


def _write_black_head_video(path: pathlib.Path, spec: _HeadVideoSpec, length: int) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame_period = 1 / spec.fps
        black = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
        with av.open(str(path), "w", format="mp4") as container:
            stream = container.add_stream(spec.codec, rate=spec.fps)
            stream.width, stream.height = spec.width, spec.height
            stream.pix_fmt = spec.pixel_format
            # Keep random access cheap when many episodes share this clip.
            stream.gop_size = 2
            for index in range(length):
                frame = av.VideoFrame.from_ndarray(black, format="rgb24")
                frame.pts = index
                frame.time_base = frame_period
                container.mux(stream.encode(frame))
            container.mux(stream.encode())

        # Every UMI episode starts at frame 0 and can end at any frame in this clip.
        decoded = 0
        with av.open(str(path)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if frame.pts is None or frame.pts * frame.time_base != index * frame_period:
                    raise ValueError(f"unexpected PTS at frame {index}: {frame.pts} with time base {frame.time_base}")
                decoded += 1
        if decoded != length:
            raise ValueError(f"decoded {decoded} frames, expected {length}")
    except (OSError, ValueError, av.error.FFmpegError) as error:
        raise SystemExit(f"Could not encode and verify black head video {path}: {error}") from error


def _vectors(source: Source, key: str, dim: int = rebase.HAND_DIM) -> np.ndarray:
    values = np.stack(source.data[key].to_numpy())
    if values.shape[1:] != (dim,) or values.dtype != np.float32:
        raise SystemExit(f"{source.root}: {key} must contain {dim}D float32 vectors")
    return values


def _raw_umi_dim(source: Source) -> int:
    """Validate both declarations before dropping headset pose and velocity columns."""
    features = source.info["features"]
    shape = features["observation.state"].get("shape")
    if shape != features["action"].get("shape"):
        raise SystemExit(f"{source.root}: state and action dims differ")
    if not isinstance(shape, list) or len(shape) != 1 or shape[0] not in rebase.SOURCE_DIMS:
        raise SystemExit(f"{source.root}: expected 20D, 29D or 41D UMI vectors, got {shape}")
    for key in VECTOR_KEYS:
        names = features[key].get("names") or []
        if len(names) != shape[0] or names[: rebase.HAND_DIM] != UMI_NAMES:
            raise SystemExit(f"{source.root}: {key} requires the 20D per-side-grouped layout first, got {names}")
    return shape[0]


def main(args: Args) -> None:
    head_key = args.head_camera_key
    if args.umi_head_camera_key is not None and head_key is None:
        raise SystemExit("--umi-head-camera-key requires --head-camera-key")
    if args.task_prompt is not None and not args.chunk_relative:
        raise SystemExit("--task-prompt requires --chunk-relative")
    home_root = args.lerobot_home or pathlib.Path(
        os.environ.get("HF_LEROBOT_HOME", pathlib.Path.home() / ".cache/huggingface/lerobot")
    )
    dst = home_root / args.dst_repo_id
    umi_root, robot_root = home_root / args.umi_repo_id, home_root / args.robot_repo_id
    resolved_dst = dst.resolve()
    for src in (umi_root.resolve(), robot_root.resolve()):
        if resolved_dst.is_relative_to(src) or src.is_relative_to(resolved_dst):
            raise SystemExit(f"--dst-repo-id {args.dst_repo_id} overlaps a source: {src}")
    if dst.is_symlink():
        raise SystemExit(f"{dst} is a symlink; choose a dataset directory.")
    if dst.exists() and not args.overwrite:
        raise SystemExit(f"{dst} exists; pass --overwrite to replace it.")
    umi, robot = load_source(umi_root), load_source(robot_root)

    umi_dim = rebase.HAND_DIM
    if args.chunk_relative:
        for source in (umi, robot):
            if (source.root / REBASE_PROVENANCE).exists():
                raise SystemExit(
                    f"{source.root}: {REBASE_PROVENANCE} marks a re-based dataset; chunk-relative merging "
                    "needs the raw recording and the robot's own poses."
                )
        convention = umi.info.get("tcp_frame_convention")
        if convention != CHUNK_RELATIVE_CONVENTION:
            raise SystemExit(
                f"{umi.root}: meta/info.json must declare tcp_frame_convention "
                f"{CHUNK_RELATIVE_CONVENTION!r}; got {convention!r}"
            )
        umi_dim = _raw_umi_dim(umi)

    if umi.info["fps"] != robot.info["fps"]:
        raise SystemExit(f"fps differs: UMI {umi.info['fps']}, robot {robot.info['fps']}")

    prompt = None
    if args.task_prompt is not None:
        prompt = args.task_prompt.strip()
        if not prompt:
            raise SystemExit("--task-prompt must not be blank")
        if len(umi.tasks) != 1 or len(robot.tasks) != 1:
            raise SystemExit(
                f"--task-prompt needs exactly one task per source.\n  UMI:   {umi.tasks}\n  robot: {robot.tasks}"
            )
    elif umi.tasks != robot.tasks:
        raise SystemExit(f"The tasks differ.\n  UMI:   {umi.tasks}\n  robot: {robot.tasks}")

    order = {
        key: dim_order(
            UMI_NAMES if args.chunk_relative else umi.info["features"][key]["names"],
            robot.info["features"][key]["names"],
        )
        for key in VECTOR_KEYS
    }

    # ---- frames: both domains in the same 20D hand layout, with absolute targets
    columns = [*VECTOR_KEYS, *FRAME_COLUMNS]
    umi_data = umi.data[columns].copy()
    robot_data = robot.data.copy()
    for key in VECTOR_KEYS:
        hands = _vectors(umi, key, umi_dim)[:, : rebase.HAND_DIM]
        values = _vectors(robot, key)[:, order[key]]
        if args.chunk_relative:
            if not np.isfinite(hands).all() or not np.isfinite(values).all():
                raise SystemExit(f"{key} contains non-finite hand values")
            umi_data[key] = list(hands)
            # State and action are both absolute Flexiv poses, so both change axes.
            values = gripper_frame.change_tcp_basis(values, gripper_frame.UMI_AXES_IN_FLEXIV)
        robot_data[key] = list(values)
    robot_data["episode_index"] += len(umi.episodes)
    out = pd.concat([umi_data, robot_data[columns]], ignore_index=True)
    if prompt is not None:
        out["task_index"] = 0
    out["index"] = np.arange(len(out))

    explicit_umi_head = args.umi_head_camera_key is not None
    video_keys, umi_episodes = VIDEO_KEYS, umi.episodes
    head_provenance, black_video = None, None
    if head_key is not None:
        if head_key in (*columns, *VIDEO_KEYS, HEAD_VALID_KEY):
            raise SystemExit(f"--head-camera-key must be distinct from existing merge columns: {head_key!r}")
        for source in (umi, robot):
            if HEAD_VALID_KEY in source.info["features"] or HEAD_VALID_KEY in source.data:
                raise SystemExit(
                    f"{source.root}: already contains {HEAD_VALID_KEY}; nested head merges are unsupported"
                )
        spec = _head_video_spec(robot, head_key)
        umi_has_head = explicit_umi_head or head_key in umi.info["features"]
        head_provenance = {
            "key": head_key,
            "feature_source": "robot",
            "head_valid": {"key": HEAD_VALID_KEY, "umi": umi_has_head, "robot": True},
            "black_video": None,
        }
        if umi_has_head:
            umi_head_key = args.umi_head_camera_key if args.umi_head_camera_key is not None else head_key
            umi_spec = _head_video_spec(umi, umi_head_key, expected=None if explicit_umi_head else spec)
            if explicit_umi_head:
                head_provenance["source_keys"] = {"umi": umi_head_key, "robot": head_key}
                head_provenance["pixel_formats"] = {"umi": umi_spec.pixel_format, "robot": spec.pixel_format}
                umi_episodes = umi.episodes.assign(
                    **{
                        f"videos/{head_key}/{field}": umi.episodes[f"videos/{umi_head_key}/{field}"]
                        for field in VIDEO_FIELDS
                    }
                )
        else:
            fps = umi.info["fps"]
            if not np.allclose(
                umi.data["timestamp"], umi.data["frame_index"] / fps, rtol=0, atol=HEAD_TIMESTAMP_TOLERANCE_S
            ):
                raise SystemExit(f"{umi.root}: shared black head video requires timestamp = frame_index / {fps}")
            umi_episodes = umi.episodes.assign(
                **{
                    f"videos/{head_key}/chunk_index": 0,
                    f"videos/{head_key}/file_index": 0,
                    f"videos/{head_key}/from_timestamp": 0.0,
                    f"videos/{head_key}/to_timestamp": umi.episodes["length"] / fps,
                }
            )
            path = _video_path(umi.info, head_key, 0, 0)
            length = int(umi.episodes["length"].max())
            black_video = (path, spec, length)
            head_provenance["black_video"] = {"path": path, "episodes": [0, len(umi.episodes)], "frames": length}
        # LeRobot serializes each shape-[1] boolean as a Parquet scalar.
        out[HEAD_VALID_KEY] = np.repeat([umi_has_head, True], [len(umi.data), len(robot.data)])
        video_keys = (*VIDEO_KEYS, head_key)

    # ---- videos: the robot files are numbered on from the last UMI file of each camera
    chunks_size = umi.info["chunks_size"]
    robot_episodes = robot.episodes.copy()
    robot_episodes["episode_index"] += len(umi.episodes)
    links, linked_files, shapes = [], {}, {}
    for key in video_keys:
        umi_files = video_files(umi_episodes, key)
        last_chunk, last_file = umi_files[-1]
        first_free = last_chunk * chunks_size + last_file + 1
        moved = {old: divmod(first_free + i, chunks_size) for i, old in enumerate(video_files(robot.episodes, key))}
        chunk_column, file_column = f"videos/{key}/chunk_index", f"videos/{key}/file_index"
        new = [moved[old] for old in zip(robot_episodes[chunk_column], robot_episodes[file_column], strict=True)]
        robot_episodes[chunk_column] = [chunk for chunk, _ in new]
        robot_episodes[file_column] = [file for _, file in new]

        synthetic = key == head_key and black_video is not None
        umi_key = args.umi_head_camera_key if key == head_key and args.umi_head_camera_key is not None else key
        umi_links = (
            []
            if synthetic
            else [(_video_path(umi.info, umi_key, *old), _video_path(umi.info, key, *old)) for old in umi_files]
        )
        linked_files[key] = {
            "umi": [old for old, _ in umi_links],
            "robot": {
                _video_path(robot.info, key, *old): _video_path(umi.info, key, *new) for old, new in moved.items()
            },
        }
        links += [(umi.root / old, new) for old, new in umi_links]
        links += [(robot.root / old, new) for old, new in linked_files[key]["robot"].items()]
        shapes[key] = {
            "umi": None if synthetic else umi.info["features"][umi_key]["shape"],
            "robot": robot.info["features"][key]["shape"],
        }
        if not synthetic and shapes[key]["umi"] != shapes[key]["robot"]:
            logger.warning(
                "%s: UMI frames are %s and robot frames are %s; info.json keeps the %s shape",
                key,
                shapes[key]["umi"],
                shapes[key]["robot"],
                "robot" if key == head_key else "UMI",
            )
    if missing := [str(src) for src, _ in links if not src.is_file()]:
        raise SystemExit(f"Missing video files: {missing}")

    # ---- episodes: only the columns LeRobot reads, plus the rebuilt state/action stats
    kept = [
        "episode_index",
        "tasks",
        "length",
        *(f"videos/{key}/{field}" for key in video_keys for field in VIDEO_FIELDS),
    ]
    episodes = pd.concat([umi_episodes[kept], robot_episodes[kept]], ignore_index=True)
    if prompt is not None:
        episodes["tasks"] = [[prompt]] * len(episodes)
    episodes["dataset_to_index"] = np.cumsum(episodes["length"].to_numpy())
    episodes["dataset_from_index"] = episodes["dataset_to_index"] - episodes["length"]
    for column in ("data/chunk_index", "data/file_index", "meta/episodes/chunk_index", "meta/episodes/file_index"):
        episodes[column] = 0
    stats = {}
    for key in VECTOR_KEYS:
        values = np.stack(out[key].to_numpy()).astype(np.float64)
        stats[key] = rebase._stats(values)
        per_episode = [
            rebase._stats(values[start:stop])
            for start, stop in zip(episodes["dataset_from_index"], episodes["dataset_to_index"], strict=True)
        ]
        for stat in stats[key]:
            episodes[f"stats/{key}/{stat}"] = [episode_stats[stat] for episode_stats in per_episode]

    info = dict(umi.info)
    info["features"] = {key: feature for key, feature in umi.info["features"].items() if key in (*columns, *VIDEO_KEYS)}
    if args.chunk_relative:
        for key in VECTOR_KEYS:
            info["features"][key] = {**info["features"][key], "shape": [rebase.HAND_DIM], "names": UMI_NAMES}
    if prompt is not None:
        info["total_tasks"] = 1
    if head_key is not None:
        info["features"][head_key] = robot.info["features"][head_key]
        info["features"][HEAD_VALID_KEY] = {"dtype": "bool", "shape": [1], "names": None}
    info["total_episodes"] = len(episodes)
    info["total_frames"] = len(out)
    info["splits"] = {"train": f"0:{len(episodes)}"}

    provenance = {
        "sources": {"umi": args.umi_repo_id, "robot": args.robot_repo_id},
        # Half-open ranges in the merged dataset. Robot episode e is merged episode e + the UMI episode count.
        "episodes": {"umi": [0, len(umi.episodes)], "robot": [len(umi.episodes), len(episodes)]},
        "frames": {"umi": [0, len(umi.data)], "robot": [len(umi.data), len(out)]},
        # merged[i] = robot[robot_dim_order[i]]
        "robot_dim_order": order,
        "video_files": linked_files,
        "video_shapes": shapes,
    }
    if head_provenance is not None:
        provenance["head_camera"] = head_provenance
    if args.chunk_relative:
        provenance["chunk_relative"] = {
            "umi_source_dim": umi_dim,
            "tcp_frame_convention": CHUNK_RELATIVE_CONVENTION,
            "umi_axes_in_flexiv": gripper_frame.UMI_AXES_IN_FLEXIV.tolist(),
            "robot": "forward-04 arm pair, coincident TCP origins",
        }
        if prompt is not None:
            provenance["chunk_relative"]["task_prompt"] = prompt
            provenance["chunk_relative"]["source_tasks"] = {"umi": umi.tasks, "robot": robot.tasks}

    # ---- stage next to the destination so a failed write or video link leaves the old dataset alone.
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}-") as tmp:
        staging = pathlib.Path(tmp) / "dataset"
        (staging / "data/chunk-000").mkdir(parents=True)
        out.to_parquet(staging / "data/chunk-000/file-000.parquet", index=False)
        (staging / "meta/episodes/chunk-000").mkdir(parents=True)
        episodes.to_parquet(staging / "meta/episodes/chunk-000/file-000.parquet", index=False)
        if prompt is None:
            shutil.copy2(umi.root / "meta/tasks.parquet", staging / "meta/tasks.parquet")
        else:
            tasks = pd.read_parquet(umi.root / "meta/tasks.parquet")
            pd.DataFrame({"task_index": [0]}, index=pd.Index([prompt], name=tasks.index.name)).to_parquet(
                staging / "meta/tasks.parquet"
            )
        (staging / "meta/info.json").write_text(json.dumps(info, indent=4))
        (staging / "meta/stats.json").write_text(json.dumps(stats, indent=4))
        (staging / "meta/merge.json").write_text(json.dumps(provenance, indent=2))
        if black_video is not None:
            path, spec, length = black_video
            _write_black_head_video(staging / path, spec, length)
        for src_file, name in links:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(src_file, target)
        if dst.exists():
            if not args.overwrite:
                raise SystemExit(f"{dst} exists; pass --overwrite to replace it.")
            shutil.rmtree(dst)
        staging.rename(dst)
    logger.info(
        "Wrote %d + %d episodes / %d + %d frames to %s",
        len(umi.episodes),
        len(robot.episodes),
        len(umi.data),
        len(robot.data),
        dst,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(tyro.cli(Args))
