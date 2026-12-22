"""Tests for appending a real-robot recording to a re-based UMI dataset.

The training config reads the merged vectors in the per-side-grouped layout without
looking at the names, so pin where the robot dims land. Also pin that the UMI rows are
unchanged and that every episode still points at its own frames and video file.
"""

import dataclasses
import errno
from fractions import Fraction
import json

import numpy as np
import pandas as pd
import pytest

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import merge_robot_dataset as merge

_POSE = ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6")
_LEFT_TCP = [f"left_tcp.{axis}" for axis in _POSE]
_RIGHT_TCP = [f"right_tcp.{axis}" for axis in _POSE]
UMI_NAMES = [*_LEFT_TCP, "left_gripper.pos", *_RIGHT_TCP, "right_gripper.pos"]
ROBOT_NAMES = [*_LEFT_TCP, *_RIGHT_TCP, "left_gripper.pos", "right_gripper.pos"]
LEFT, RIGHT, HEAD = "observation.images.left_wrist", "observation.images.right_wrist", "observation.images.head"
# The UMI source has three left-wrist files and two right-wrist files, so the robot's file-000 gets a
# different new index for each camera.
UMI_LENGTHS, UMI_FILES = [4, 3, 5], {LEFT: [0, 1, 2], RIGHT: [0, 0, 1], HEAD: [0, 0, 0]}
ROBOT_LENGTHS, ROBOT_FILES = [6, 2], {LEFT: [0, 0], RIGHT: [0, 0], HEAD: [0, 0]}


def _write_source(root, names, lengths, files, *, height, fps=30, task="pick up the cube", seed=0, stub_videos=True):
    """Minimal LeRobot v3 tree with random vectors. ``files[key][e]`` is the video file of episode ``e``."""
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    for e, length in enumerate(lengths):
        vectors = rng.standard_normal((length, len(names))).astype(np.float32)
        for t in range(length):
            rows.append(
                {
                    "action": vectors[min(t + 1, length - 1)],
                    "observation.state": vectors[t],
                    "observation.extra": np.zeros(2, dtype=np.float32),
                    "timestamp": np.float32(t / fps),
                    "frame_index": t,
                    "episode_index": e,
                    "index": len(rows),
                    "task_index": 0,
                }
            )
        episode_meta = {"episode_index": e, "tasks": [task], "length": length, "stats/timestamp/min": [0.0]}
        for key, file_of in files.items():
            start = sum(n for n, file in zip(lengths[:e], file_of, strict=False) if file == file_of[e]) / fps
            episode_meta[f"videos/{key}/chunk_index"] = 0
            episode_meta[f"videos/{key}/file_index"] = file_of[e]
            episode_meta[f"videos/{key}/from_timestamp"] = start
            episode_meta[f"videos/{key}/to_timestamp"] = start + length / fps
            if stub_videos:
                video = root / f"videos/{key}/chunk-000/file-{file_of[e]:03d}.mp4"
                video.parent.mkdir(parents=True, exist_ok=True)
                video.write_text(f"{root.name} {key} {file_of[e]}")
        meta.append(episode_meta)
    frames = pd.DataFrame(rows)
    (root / "data/chunk-000").mkdir(parents=True)
    frames.to_parquet(root / "data/chunk-000/file-000.parquet")
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pd.DataFrame(meta).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=[task]).to_parquet(root / "meta/tasks.parquet")
    features = {key: {"dtype": "float32", "shape": [len(names)], "names": names} for key in merge.VECTOR_KEYS}
    features["observation.extra"] = {"dtype": "float32", "shape": [2], "names": ["a", "b"]}
    features |= {key: {"dtype": "video", "shape": [height, 640, 3]} for key in files}
    features |= {column: {"dtype": "int64", "shape": [1], "names": None} for column in merge.FRAME_COLUMNS}
    info = {
        "fps": fps,
        "chunks_size": 1000,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "total_episodes": len(lengths),
        "total_frames": len(frames),
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    return frames


def _merge(tmp_path, **robot_kwargs):
    """Write a UMI and a robot source, merge them, and return (UMI frames, robot frames, merged root)."""
    umi = _write_source(tmp_path / "Xense/umi", UMI_NAMES, UMI_LENGTHS, UMI_FILES, height=1080, seed=0)
    robot_kwargs = {"names": ROBOT_NAMES, "height": 480, "seed": 1} | robot_kwargs
    robot = _write_source(tmp_path / "Xense/robot", lengths=ROBOT_LENGTHS, files=ROBOT_FILES, **robot_kwargs)
    args = merge.Args(
        umi_repo_id="Xense/umi",
        robot_repo_id="Xense/robot",
        dst_repo_id="Xense/dst",
        lerobot_home=tmp_path,
        overwrite=True,
    )
    merge.main(args)
    return umi, robot, tmp_path / "Xense/dst"


def test_dim_order_follows_names():
    assert merge.dim_order(UMI_NAMES, ROBOT_NAMES) == [*range(9), 18, *range(9, 18), 19]
    assert merge.dim_order(UMI_NAMES, UMI_NAMES) == list(range(20))


def test_dim_order_rejects_other_layouts():
    with pytest.raises(SystemExit, match="feature names differ"):
        merge.dim_order(UMI_NAMES, [*ROBOT_NAMES[:-1], "right_gripper.width"])
    with pytest.raises(SystemExit, match="feature names differ"):
        merge.dim_order(UMI_NAMES, ROBOT_NAMES[:-1])
    # The two repo ids swapped: the "UMI" dataset is in the robot's layout.
    with pytest.raises(SystemExit, match="not in the 20D per-side-grouped layout"):
        merge.dim_order(ROBOT_NAMES, UMI_NAMES)
    # The policy consumes dimensions positionally, even if both datasets have the same names.
    misordered = [UMI_NAMES[1], UMI_NAMES[0], *UMI_NAMES[2:]]
    with pytest.raises(SystemExit, match="not in the 20D per-side-grouped layout"):
        merge.dim_order(misordered, ROBOT_NAMES)


def test_frames_keep_umi_rows_and_regroup_robot_dims(tmp_path):
    umi, robot, dst = _merge(tmp_path)
    out = pd.read_parquet(dst / "data/chunk-000/file-000.parquet")

    assert list(out.columns) == [*merge.VECTOR_KEYS, *merge.FRAME_COLUMNS]  # no observation.extra
    np.testing.assert_array_equal(out["index"], np.arange(len(umi) + len(robot)))
    np.testing.assert_array_equal(out["episode_index"], np.repeat(np.arange(5), [*UMI_LENGTHS, *ROBOT_LENGTHS]))
    np.testing.assert_array_equal(out["frame_index"], np.concatenate([umi["frame_index"], robot["frame_index"]]))
    np.testing.assert_array_equal(out["timestamp"], np.concatenate([umi["timestamp"], robot["timestamp"]]))
    assert out["timestamp"].dtype == np.float32

    for key in merge.VECTOR_KEYS:
        merged = np.stack(out[key].to_numpy())
        assert merged.dtype == np.float32
        assert merged[: len(umi)].tobytes() == np.stack(umi[key].to_numpy()).tobytes()
        from_robot, source = merged[len(umi) :], np.stack(robot[key].to_numpy())
        np.testing.assert_array_equal(from_robot[:, 0:9], source[:, 0:9])  # left TCP
        np.testing.assert_array_equal(from_robot[:, 9], source[:, 18])  # left gripper
        np.testing.assert_array_equal(from_robot[:, 10:19], source[:, 9:18])  # right TCP
        np.testing.assert_array_equal(from_robot[:, 19], source[:, 19])  # right gripper


def test_episodes_point_at_their_frames_and_video_files(tmp_path):
    umi, _, dst = _merge(tmp_path)
    out = pd.read_parquet(dst / "data/chunk-000/file-000.parquet")
    episodes = pd.read_parquet(dst / "meta/episodes/chunk-000/file-000.parquet")
    umi_episodes = pd.read_parquet(tmp_path / "Xense/umi/meta/episodes/chunk-000/file-000.parquet")
    robot_episodes = pd.read_parquet(tmp_path / "Xense/robot/meta/episodes/chunk-000/file-000.parquet")

    np.testing.assert_array_equal(episodes["episode_index"], np.arange(5))
    np.testing.assert_array_equal(episodes["length"], [*UMI_LENGTHS, *ROBOT_LENGTHS])
    np.testing.assert_array_equal(episodes["dataset_from_index"], [0, 4, 7, 12, 18])
    np.testing.assert_array_equal(episodes["dataset_to_index"], [4, 7, 12, 18, 20])
    assert [list(tasks) for tasks in episodes["tasks"]] == [["pick up the cube"]] * 5
    assert not [column for column in episodes if "head" in column or column.startswith("stats/timestamp")]

    # The robot's file-000 comes after the UMI files of the same camera; timestamps inside the files are unchanged.
    np.testing.assert_array_equal(episodes[f"videos/{LEFT}/file_index"], [0, 1, 2, 3, 3])
    np.testing.assert_array_equal(episodes[f"videos/{RIGHT}/file_index"], [0, 0, 1, 2, 2])
    for key in merge.VIDEO_KEYS:
        np.testing.assert_array_equal(episodes[f"videos/{key}/chunk_index"], 0)
        for field in ("from_timestamp", "to_timestamp"):
            column = f"videos/{key}/{field}"
            np.testing.assert_array_equal(episodes[column], [*umi_episodes[column], *robot_episodes[column]])
    for key, robot_file in ((LEFT, 3), (RIGHT, 2)):
        linked = dst / f"videos/{key}/chunk-000/file-{robot_file:03d}.mp4"
        assert linked.samefile(tmp_path / f"Xense/robot/videos/{key}/chunk-000/file-000.mp4")
        assert linked.read_text() == f"robot {key} 0"
        for umi_file in set(UMI_FILES[key]):
            name = f"videos/{key}/chunk-000/file-{umi_file:03d}.mp4"
            assert (dst / name).samefile(tmp_path / "Xense/umi" / name)
        assert len(list((dst / "videos" / key).rglob("*.mp4"))) == robot_file + 1
    assert sorted(path.name for path in (dst / "videos").iterdir()) == sorted(merge.VIDEO_KEYS)

    global_stats = json.loads((dst / "meta/stats.json").read_text())
    assert sorted(global_stats) == sorted(merge.VECTOR_KEYS)
    for key in merge.VECTOR_KEYS:
        values = np.stack(out[key].to_numpy()).astype(np.float64)
        np.testing.assert_allclose(global_stats[key]["mean"], values.mean(axis=0))
        np.testing.assert_allclose(global_stats[key]["q99"], np.quantile(values, 0.99, axis=0))
        for _, episode in episodes.iterrows():
            rows = values[episode["dataset_from_index"] : episode["dataset_to_index"]]
            assert rows.shape[0] == episode["length"]
            np.testing.assert_allclose(episode[f"stats/{key}/min"], rows.min(axis=0))
            np.testing.assert_allclose(episode[f"stats/{key}/std"], rows.std(axis=0))
            np.testing.assert_allclose(episode[f"stats/{key}/q50"], np.quantile(rows, 0.5, axis=0))
            np.testing.assert_array_equal(episode[f"stats/{key}/count"], [len(rows)])

    info = json.loads((dst / "meta/info.json").read_text())
    assert sorted(info["features"]) == sorted([*merge.VECTOR_KEYS, *merge.VIDEO_KEYS, *merge.FRAME_COLUMNS])
    assert info["features"]["action"]["names"] == UMI_NAMES
    assert info["features"][LEFT]["shape"] == [1080, 640, 3]
    assert (info["total_episodes"], info["total_frames"], info["splits"]) == (5, 20, {"train": "0:5"})
    assert pd.read_parquet(dst / "meta/tasks.parquet").index.tolist() == ["pick up the cube"]

    provenance = json.loads((dst / "meta/merge.json").read_text())
    assert provenance["sources"] == {"umi": "Xense/umi", "robot": "Xense/robot"}
    assert provenance["episodes"] == {"umi": [0, 3], "robot": [3, 5]}
    assert provenance["frames"] == {"umi": [0, len(umi)], "robot": [len(umi), 20]}
    assert provenance["robot_dim_order"]["observation.state"] == [*range(9), 18, *range(9, 18), 19]
    assert provenance["video_files"][LEFT]["robot"] == {
        f"videos/{LEFT}/chunk-000/file-000.mp4": f"videos/{LEFT}/chunk-000/file-003.mp4"
    }
    assert provenance["video_shapes"][RIGHT] == {"umi": [1080, 640, 3], "robot": [480, 640, 3]}


@pytest.mark.parametrize(
    ("robot_kwargs", "message"),
    [
        ({"fps": 15}, "fps differs"),
        ({"task": "pick up the sponge"}, "tasks differ"),
        ({"names": [*ROBOT_NAMES[:-1], "right_gripper.width"]}, "feature names differ"),
    ],
)
def test_mismatched_sources_are_rejected_and_keep_the_destination(tmp_path, robot_kwargs, message):
    sentinel = tmp_path / "Xense/dst/existing.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep existing dataset")
    with pytest.raises(SystemExit, match=message):
        _merge(tmp_path, **robot_kwargs)
    assert sentinel.read_text() == "keep existing dataset"


def test_existing_destination_needs_overwrite(tmp_path):
    _merge(tmp_path)
    args = merge.Args(
        umi_repo_id="Xense/umi", robot_repo_id="Xense/robot", dst_repo_id="Xense/dst", lerobot_home=tmp_path
    )
    with pytest.raises(SystemExit, match="pass --overwrite"):
        merge.main(args)
    for destination in ("Xense/umi", "Xense/../Xense/umi", "Xense/umi/child", "Xense"):
        with pytest.raises(SystemExit, match="overlaps a source"):
            merge.main(dataclasses.replace(args, dst_repo_id=destination, overwrite=True))
    assert (tmp_path / "Xense/umi/meta/info.json").exists()


def test_bad_frame_index_is_rejected(tmp_path):
    root = tmp_path / "umi"
    frames = _write_source(root, UMI_NAMES, UMI_LENGTHS, UMI_FILES, height=1080)
    frames.loc[1, "frame_index"] = 0
    frames.to_parquet(root / "data/chunk-000/file-000.parquet")
    with pytest.raises(SystemExit, match="index or frame_index is not contiguous"):
        merge.load_source(root)


def test_failed_hard_link_keeps_the_destination(tmp_path, monkeypatch):
    sentinel = tmp_path / "Xense/dst/existing.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep existing dataset")

    def fail_link(*args):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(merge.os, "link", fail_link)
    with pytest.raises(OSError, match="cross-device link"):
        _merge(tmp_path)
    assert sentinel.read_text() == "keep existing dataset"
    assert not list(sentinel.parent.parent.glob(".dst-*"))


_FPS = 30
_HEIGHT, _WIDTH = 24, 32
_ROBOT_HEAD_PREROLL = 2
_INFO = "meta/info.json"
_FRAMES = "data/chunk-000/file-000.parquet"
_EPISODES = "meta/episodes/chunk-000/file-000.parquet"
_HEAD_FILE_0 = f"videos/{HEAD}/chunk-000/file-000.mp4"
_HEAD_FILE_1 = f"videos/{HEAD}/chunk-000/file-001.mp4"


def _encode_test_video(av, path, *, width, length, codec, fps=_FPS, pixel_format="yuv420p"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.height, stream.width = _HEIGHT, width
        stream.pix_fmt = pixel_format
        stream.gop_size = 2
        for index in range(length):
            rgb = np.full((_HEIGHT, width, 3), 30 + 12 * index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _head_sources(
    tmp_path,
    *,
    umi_has_head=False,
    umi_head_width=_WIDTH,
    umi_head_codec="libx264",
    umi_head_key=HEAD,
    umi_head_pixel_format="yuv420p",
):
    import av

    args = merge.Args("Xense/umi", "Xense/robot", "Xense/dst", tmp_path, overwrite=True, head_camera_key=HEAD)
    umi_files = {key: UMI_FILES[key] for key in merge.VIDEO_KEYS}
    if umi_has_head:
        umi_files[umi_head_key] = UMI_FILES[HEAD]
    for repo_id, names, lengths, files in (
        (args.umi_repo_id, UMI_NAMES, UMI_LENGTHS, umi_files),
        (args.robot_repo_id, ROBOT_NAMES, ROBOT_LENGTHS, ROBOT_FILES),
    ):
        root = tmp_path / repo_id
        is_robot = repo_id == args.robot_repo_id
        _write_source(root, names, lengths, files, height=_HEIGHT, stub_videos=False)
        info = json.loads((root / _INFO).read_text())
        info["codebase_version"] = "v3.0"
        info["data_path"] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        info["features"]["timestamp"]["dtype"] = "float32"
        episodes = pd.read_parquet(root / _EPISODES)
        for key, file_indices in files.items():
            width, codec, pixel_format = _WIDTH, "libx264", "yuv420p"
            preroll = 0
            if key == (HEAD if is_robot else umi_head_key):
                if is_robot:
                    preroll = _ROBOT_HEAD_PREROLL
                    for field in ("from_timestamp", "to_timestamp"):
                        episodes[f"videos/{HEAD}/{field}"] += preroll / _FPS
                else:
                    width, codec = umi_head_width, umi_head_codec
                    pixel_format = umi_head_pixel_format
                info["features"][key].update(
                    names=["height", "width", "channels"] if is_robot else ["h", "w", "c"],
                    info={
                        "video.height": _HEIGHT,
                        "video.width": width,
                        "video.codec": av.Codec(codec, "w").canonical_name,
                        "video.pix_fmt": "yuv420p",
                        "video.fps": _FPS,
                        "video.channels": 3,
                        "has_audio": False,
                    },
                )
            info["features"][key]["shape"] = [_HEIGHT, width, 3]
            for file_index in sorted(set(file_indices)):
                path = root / info["video_path"].format(video_key=key, chunk_index=0, file_index=file_index)
                length = sum(n for n, index in zip(lengths, file_indices, strict=True) if index == file_index)
                _encode_test_video(
                    av, path, width=width, length=length + preroll, codec=codec, pixel_format=pixel_format
                )
        (root / _INFO).write_text(json.dumps(info))
        episodes.to_parquet(root / _EPISODES)
    return args


def test_missing_umi_head_shares_one_black_video_and_keeps_robot_offsets(tmp_path, monkeypatch):
    import av
    import datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf-cache")
    args = _head_sources(tmp_path)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    robot = tmp_path / args.robot_repo_id
    episodes = pd.read_parquet(dst / _EPISODES)
    robot_episodes = pd.read_parquet(robot / _EPISODES)

    np.testing.assert_array_equal(episodes[f"videos/{HEAD}/chunk_index"], 0)
    np.testing.assert_array_equal(episodes[f"videos/{HEAD}/file_index"], [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(episodes.loc[:2, f"videos/{HEAD}/from_timestamp"], 0)
    np.testing.assert_array_equal(episodes.loc[:2, f"videos/{HEAD}/to_timestamp"], np.array(UMI_LENGTHS) / _FPS)
    assert (robot_episodes[f"videos/{HEAD}/from_timestamp"] > 0).all()
    for field in ("from_timestamp", "to_timestamp"):
        column = f"videos/{HEAD}/{field}"
        np.testing.assert_array_equal(episodes.loc[3:, column], robot_episodes[column])

    assert sorted(path.relative_to(dst).as_posix() for path in (dst / "videos" / HEAD).rglob("*.mp4")) == [
        _HEAD_FILE_0,
        _HEAD_FILE_1,
    ]
    assert (dst / _HEAD_FILE_1).samefile(robot / _HEAD_FILE_0)
    with av.open(str(dst / _HEAD_FILE_0)) as container:
        stream = container.streams.video[0]
        assert (stream.height, stream.width) == (_HEIGHT, _WIDTH)
        assert (stream.base_rate, stream.codec.canonical_name) == (_FPS, "h264")
        assert [frame.pts * frame.time_base for frame in container.decode(video=0)] == [
            Fraction(index, _FPS) for index in range(max(UMI_LENGTHS))
        ]

    frames = pd.read_parquet(dst / _FRAMES)
    valid = frames[merge.HEAD_VALID_KEY]
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, [False] * sum(UMI_LENGTHS) + [True] * sum(ROBOT_LENGTHS))
    dataset = LeRobotDataset(args.dst_repo_id, root=dst, video_backend="pyav")
    for episode in episodes.itertuples():
        is_robot = episode.episode_index >= len(UMI_LENGTHS)
        start = round(episodes.loc[episode.episode_index, f"videos/{HEAD}/from_timestamp"] * _FPS)
        for index in (episode.dataset_from_index, episode.dataset_to_index - 1):
            sample = dataset[index]
            assert sample[merge.HEAD_VALID_KEY].item() is is_robot
            assert tuple(sample[HEAD].shape) == (3, _HEIGHT, _WIDTH)
            expected_color = 30 + 12 * (start + index - episode.dataset_from_index) if is_robot else 0
            np.testing.assert_allclose(sample[HEAD].numpy() * 255, expected_color, atol=2 if is_robot else 0)

    features = json.loads((dst / _INFO).read_text())["features"]
    assert features[HEAD] == json.loads((robot / _INFO).read_text())["features"][HEAD]
    assert features[merge.HEAD_VALID_KEY] == {"dtype": "bool", "shape": [1], "names": None}
    provenance = json.loads((dst / "meta/merge.json").read_text())
    assert provenance["head_camera"] == {
        "key": HEAD,
        "feature_source": "robot",
        "head_valid": {"key": merge.HEAD_VALID_KEY, "umi": False, "robot": True},
        "black_video": {"path": _HEAD_FILE_0, "episodes": [0, 3], "frames": 5},
    }
    assert provenance["video_files"][HEAD] == {"umi": [], "robot": {_HEAD_FILE_0: _HEAD_FILE_1}}


def test_both_sources_keep_head_video_and_write_all_valid(tmp_path):
    args = _head_sources(tmp_path, umi_has_head=True)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    umi, robot = tmp_path / args.umi_repo_id, tmp_path / args.robot_repo_id
    assert pd.read_parquet(dst / _FRAMES)[merge.HEAD_VALID_KEY].all()
    assert (dst / _HEAD_FILE_0).samefile(umi / _HEAD_FILE_0)
    assert (dst / _HEAD_FILE_1).samefile(robot / _HEAD_FILE_0)
    episodes = pd.read_parquet(dst / _EPISODES)
    for field in ("from_timestamp", "to_timestamp"):
        column = f"videos/{HEAD}/{field}"
        np.testing.assert_array_equal(
            episodes[column], [*pd.read_parquet(umi / _EPISODES)[column], *pd.read_parquet(robot / _EPISODES)[column]]
        )
    assert (
        json.loads((dst / _INFO).read_text())["features"][HEAD]
        == json.loads((robot / _INFO).read_text())["features"][HEAD]
    )
    provenance = json.loads((dst / "meta/merge.json").read_text())
    assert provenance["head_camera"]["black_video"] is None
    assert provenance["head_camera"]["head_valid"]["umi"] is True


def test_explicit_umi_head_key_keeps_both_resolutions_and_original_video_references(tmp_path):
    umi_head = "observation.images.head_left"
    args = _head_sources(
        tmp_path, umi_has_head=True, umi_head_key=umi_head, umi_head_width=48, umi_head_pixel_format="yuvj420p"
    )
    args = dataclasses.replace(args, umi_head_camera_key=umi_head)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    umi, robot = tmp_path / args.umi_repo_id, tmp_path / args.robot_repo_id
    umi_head_file = f"videos/{umi_head}/chunk-000/file-000.mp4"
    assert (dst / _HEAD_FILE_0).samefile(umi / umi_head_file)
    assert (dst / _HEAD_FILE_1).samefile(robot / _HEAD_FILE_0)
    assert pd.read_parquet(dst / _FRAMES)[merge.HEAD_VALID_KEY].all()
    episodes = pd.read_parquet(dst / _EPISODES)
    assert not any(umi_head in column for column in episodes)
    for field in ("from_timestamp", "to_timestamp"):
        column = f"videos/{HEAD}/{field}"
        np.testing.assert_array_equal(
            episodes[column],
            [
                *pd.read_parquet(umi / _EPISODES)[f"videos/{umi_head}/{field}"],
                *pd.read_parquet(robot / _EPISODES)[column],
            ],
        )
    provenance = json.loads((dst / "meta/merge.json").read_text())
    assert provenance["head_camera"]["source_keys"] == {"umi": umi_head, "robot": HEAD}
    assert provenance["head_camera"]["pixel_formats"] == {"umi": "yuvj420p", "robot": "yuv420p"}
    assert provenance["head_camera"]["black_video"] is None
    assert provenance["video_shapes"][HEAD] == {"umi": [_HEIGHT, 48, 3], "robot": [_HEIGHT, _WIDTH, 3]}


def test_explicit_umi_head_key_requires_a_real_source_and_output_key(tmp_path):
    args = dataclasses.replace(_head_sources(tmp_path), umi_head_camera_key="observation.images.head_left")
    with pytest.raises(SystemExit, match="must be declared as a video feature"):
        merge.main(args)
    with pytest.raises(SystemExit, match="--umi-head-camera-key requires --head-camera-key"):
        merge.main(dataclasses.replace(args, head_camera_key=None))


@pytest.mark.parametrize(("width", "codec"), [(48, "libx264"), (_WIDTH, "mpeg4")])
def test_incompatible_umi_head_video_is_rejected(tmp_path, width, codec):
    args = _head_sources(tmp_path, umi_has_head=True, umi_head_width=width, umi_head_codec=codec)
    with pytest.raises(SystemExit, match="incompatible head video"):
        merge.main(args)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("feature", "must be declared as a video feature"),
        ("dtype", "must be declared as a video feature"),
        ("episode column", "missing head video episode columns"),
        ("video file", "Missing head video file"),
        ("fps metadata", r"head video video\.fps is 30, declared 15"),
        ("fps file", "head video fps 15 differs from dataset fps 30"),
    ],
)
def test_missing_or_inconsistent_robot_head_is_rejected(tmp_path, problem, message):
    args = _head_sources(tmp_path)
    robot = tmp_path / args.robot_repo_id
    info = json.loads((robot / _INFO).read_text())
    if problem == "feature":
        del info["features"][HEAD]
    elif problem == "dtype":
        info["features"][HEAD]["dtype"] = "image"
    elif problem == "episode column":
        episodes = pd.read_parquet(robot / _EPISODES)
        episodes.drop(columns=f"videos/{HEAD}/from_timestamp").to_parquet(robot / _EPISODES)
    elif problem == "video file":
        (robot / _HEAD_FILE_0).unlink()
    elif problem == "fps metadata":
        info["features"][HEAD]["info"]["video.fps"] = 15
    elif problem == "fps file":
        import av

        _encode_test_video(av, robot / _HEAD_FILE_0, width=_WIDTH, length=10, codec="libx264", fps=15)
    (robot / _INFO).write_text(json.dumps(info))
    with pytest.raises(SystemExit, match=message):
        merge.main(args)


@pytest.mark.parametrize("repo_id", ["Xense/umi", "Xense/robot"])
def test_head_merge_rejects_existing_head_valid(tmp_path, repo_id):
    args = _head_sources(tmp_path)
    path = tmp_path / repo_id / _FRAMES
    pd.read_parquet(path).assign(**{merge.HEAD_VALID_KEY: True}).to_parquet(path)
    with pytest.raises(SystemExit, match="nested head merges are unsupported"):
        merge.main(args)


def test_black_head_video_requires_frame_aligned_umi_timestamps(tmp_path):
    args = _head_sources(tmp_path)
    path = tmp_path / args.umi_repo_id / _FRAMES
    frames = pd.read_parquet(path)
    frames.loc[1, "timestamp"] += np.float32(0.001)
    frames.to_parquet(path)
    with pytest.raises(SystemExit, match="shared black head video requires timestamp"):
        merge.main(args)


def test_failed_black_head_encoding_keeps_the_destination(tmp_path, monkeypatch):
    import av

    args = _head_sources(tmp_path)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    runs = []
    open_video = av.open

    def fail_encode(file, mode="r", *args, **kwargs):
        if mode == "w":
            runs.append(file)
            with open(file, "wb") as partial_video:
                partial_video.write(b"partial mp4")
            raise OSError("encoder failure")
        return open_video(file, mode, *args, **kwargs)

    monkeypatch.setattr(av, "open", fail_encode)
    with pytest.raises(SystemExit, match=r"Could not encode and verify black head video.*encoder failure"):
        merge.main(args)
    assert len(runs) == 1
    assert (dst / _INFO).is_file()
    with open_video(str(dst / _HEAD_FILE_0)) as container:
        assert len(list(container.decode(video=0))) == max(UMI_LENGTHS)
    assert (dst / _HEAD_FILE_1).samefile(tmp_path / args.robot_repo_id / _HEAD_FILE_0)
    assert not list(dst.parent.glob(".dst-*"))


_UMI_HEAD = "observation.images.head_left"
_UMI29 = [*UMI_NAMES, *(f"head.{axis}" for axis in _POSE)]


def _chunk_sources(tmp_path, *, names=_UMI29, robot_task="pick up the cube", with_head=False):
    """Use the existing video fixtures, with proper rotations for testing absolute-target recovery."""
    if with_head:
        args = _head_sources(tmp_path, umi_has_head=True, umi_head_key=_UMI_HEAD, umi_head_width=48)
        args = dataclasses.replace(args, umi_head_camera_key=_UMI_HEAD)
    else:
        args = merge.Args("Xense/umi", "Xense/robot", "Xense/dst", tmp_path)
        _write_source(tmp_path / args.umi_repo_id, UMI_NAMES, UMI_LENGTHS, UMI_FILES, height=1080)
        _write_source(
            tmp_path / args.robot_repo_id, ROBOT_NAMES, ROBOT_LENGTHS, ROBOT_FILES, height=480, task=robot_task
        )

    umi = tmp_path / args.umi_repo_id
    info = json.loads((umi / _INFO).read_text())
    info["tcp_frame_convention"] = "mirrored-v1"
    for key in merge.VECTOR_KEYS:
        info["features"][key].update(shape=[len(names)], names=names)
    (umi / _INFO).write_text(json.dumps(info))

    for root, offsets in ((umi, (0, 10)), (tmp_path / args.robot_repo_id, (0, 9))):
        frames = pd.read_parquet(root / _FRAMES)
        for key in merge.VECTOR_KEYS:
            values = np.stack(frames[key])
            for start in offsets:
                tcp = values[:, start : start + 9]
                tcp[:] = gripper_frame.matrix_to_pose9(gripper_frame.pose9_to_matrix(tcp))
            if root == umi:
                values = np.pad(values, ((0, 0), (0, len(names) - 20)), constant_values=42)
            frames[key] = list(values)
        frames.to_parquet(root / _FRAMES)
    return dataclasses.replace(args, chunk_relative=True)


@pytest.mark.parametrize(
    "names", [UMI_NAMES, _UMI29, [*_UMI29, *(f"v{i}" for i in range(12))]], ids=["20D", "29D", "41D"]
)
def test_chunk_relative_keeps_umi_hands_and_converts_robot_axes(tmp_path, names):
    args = _chunk_sources(tmp_path, names=names)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    umi = pd.read_parquet(tmp_path / args.umi_repo_id / _FRAMES)
    robot = pd.read_parquet(tmp_path / args.robot_repo_id / _FRAMES)
    out = pd.read_parquet(dst / _FRAMES)
    info = json.loads((dst / _INFO).read_text())
    stats = json.loads((dst / "meta/stats.json").read_text())
    episode = pd.read_parquet(dst / _EPISODES).iloc[len(UMI_LENGTHS)]
    for key in merge.VECTOR_KEYS:
        merged = np.stack(out[key])
        assert merged.dtype == np.float32
        assert info["features"][key]["shape"] == [20]
        assert info["features"][key]["names"] == UMI_NAMES
        np.testing.assert_array_equal(merged[: len(umi)], np.stack(umi[key])[:, :20])
        actual = merged[len(umi) :]
        raw = np.stack(robot[key])[:, [*range(9), 18, *range(9, 18), 19]]
        fixed = [0, 1, 2, 9, 10, 11, 12, 19]
        np.testing.assert_array_equal(actual[:, fixed], raw[:, fixed])
        for tcp in (slice(0, 9), slice(10, 19)):
            # UMI +X/+Y/+Z correspond to Flexiv +Z/+X/+Y on each hand.
            expected = gripper_frame.pose9_to_matrix(raw[:, tcp])[:, :3, [2, 0, 1]]
            np.testing.assert_allclose(gripper_frame.pose9_to_matrix(actual[:, tcp])[:, :3, :3], expected, atol=1e-6)
        np.testing.assert_allclose(stats[key]["mean"], merged.mean(axis=0, dtype=np.float64))
        np.testing.assert_allclose(
            episode[f"stats/{key}/mean"], actual[: ROBOT_LENGTHS[0]].mean(axis=0, dtype=np.float64)
        )

    chunk = json.loads((dst / "meta/merge.json").read_text())["chunk_relative"]
    assert chunk["umi_source_dim"] == len(names)
    assert chunk["tcp_frame_convention"] == "mirrored-v1"
    np.testing.assert_array_equal(chunk["umi_axes_in_flexiv"], gripper_frame.UMI_AXES_IN_FLEXIV)


@pytest.mark.parametrize("with_head", [False, True])
def test_chunk_relative_training_targets_round_trip_through_deployment(tmp_path, with_head):
    from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_trajectory
    from examples.xtac_umi_bi_flexiv_rizon4_rt.policy_adapter import XtacUmiPolicyAdapter
    import openpi.policies.xtac_umi_frame_relative_policy as frame_relative

    args = _chunk_sources(tmp_path, with_head=with_head)
    merge.main(args)
    dst = tmp_path / args.dst_repo_id
    out = pd.read_parquet(dst / _FRAMES)
    assert (HEAD in json.loads((dst / _INFO).read_text())["features"]) == with_head
    assert (merge.HEAD_VALID_KEY in out) == with_head
    if with_head:
        assert out[merge.HEAD_VALID_KEY].all()
        assert json.loads((dst / "meta/merge.json").read_text())["head_camera"]["source_keys"] == {
            "umi": _UMI_HEAD,
            "robot": HEAD,
        }

    # Anchor at the first frame of the robot episode and predict four targets from its second frame.
    merged = out.iloc[sum(UMI_LENGTHS) :]
    pair = np.stack(merged["observation.state"].iloc[:2])
    targets = np.stack(merged["action"].iloc[1:5])
    robot = pd.read_parquet(tmp_path / args.robot_repo_id / _FRAMES)
    order = merge.dim_order(UMI_NAMES, ROBOT_NAMES)
    original_pair = np.stack(robot["observation.state"].iloc[:2])[:, order]
    expected = np.stack(robot["action"].iloc[1:5])[:, order]
    encode = frame_relative.XtacUmiFrameRelativePoses(action_representation="chunk_relative")
    decode = frame_relative.XtacUmiFrameAbsolutePoses(action_representation="chunk_relative")
    relative = encode({"state": pair, "actions": targets})["actions"]
    np.testing.assert_allclose(replay_trajectory.decode_chunk(original_pair[1], relative), expected, atol=1e-5)

    class Server:
        def infer(self, obs):
            np.testing.assert_allclose(obs["state"], pair, atol=1e-6)
            assert ("head" in obs["images"]) == with_head
            return decode({**encode(obs), "actions": relative})

    client = XtacUmiPolicyAdapter(Server(), convert_tcp_axes=True, use_head_camera=with_head)
    images = {key: np.zeros((8, 8, 3), dtype=np.uint8) for key in ("head", "left_wrist", "right_wrist")}
    result = client.infer({"state": original_pair, "images": images})
    np.testing.assert_allclose(result["actions"], expected, atol=1e-5)


def test_chunk_relative_task_prompt_normalizes_single_task_labels(tmp_path):
    args = _chunk_sources(tmp_path, robot_task="pick the cube up")
    with pytest.raises(SystemExit, match="tasks differ"):
        merge.main(args)
    prompt = "pick up the cube"
    merge.main(dataclasses.replace(args, task_prompt=prompt))
    dst = tmp_path / args.dst_repo_id
    assert pd.read_parquet(dst / "meta/tasks.parquet")["task_index"].to_dict() == {prompt: 0}
    assert all(list(tasks) == [prompt] for tasks in pd.read_parquet(dst / _EPISODES)["tasks"])
    np.testing.assert_array_equal(pd.read_parquet(dst / _FRAMES)["task_index"], 0)


def test_task_prompt_requires_single_task_chunk_relative_sources(tmp_path):
    args = dataclasses.replace(_chunk_sources(tmp_path), task_prompt="pick up the cube")
    with pytest.raises(SystemExit, match="requires --chunk-relative"):
        merge.main(dataclasses.replace(args, chunk_relative=False))
    with pytest.raises(SystemExit, match="blank"):
        merge.main(dataclasses.replace(args, task_prompt="   "))
    pd.DataFrame({"task_index": [0, 1]}, index=["pick up the cube", "stack the cube"]).to_parquet(
        tmp_path / args.umi_repo_id / "meta/tasks.parquet"
    )
    with pytest.raises(SystemExit, match="exactly one task"):
        merge.main(args)


@pytest.mark.parametrize("source", ["umi", "robot"])
def test_chunk_relative_rejects_rebased_sources(tmp_path, source):
    args = _chunk_sources(tmp_path)
    (tmp_path / "Xense" / source / "meta/rebase.json").write_text("{}")
    with pytest.raises(SystemExit, match=r"rebase\.json"):
        merge.main(args)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", "tcp_frame_convention"),
        ("flexiv", "tcp_frame_convention"),
        ("reordered", "per-side-grouped"),
        ("mismatch", "dims differ"),
        ("unsupported", "20D, 29D or 41D"),
        ("wrong_shape", "must contain 20D"),
    ],
)
def test_chunk_relative_rejects_invalid_umi_metadata(tmp_path, problem, message):
    args = _chunk_sources(tmp_path)
    path = tmp_path / args.umi_repo_id / _INFO
    info = json.loads(path.read_text())
    if problem == "missing":
        del info["tcp_frame_convention"]
    elif problem == "flexiv":
        info["tcp_frame_convention"] = "flexiv"
    elif problem == "reordered":
        info["features"]["action"]["names"][:2] = UMI_NAMES[1::-1]
    elif problem == "mismatch":
        info["features"]["action"]["shape"] = [20]
    else:
        for key in merge.VECTOR_KEYS:
            info["features"][key].update(shape=[30] if problem == "unsupported" else [20], names=UMI_NAMES)
    path.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match=message):
        merge.main(args)
    assert not (tmp_path / args.dst_repo_id).exists()
