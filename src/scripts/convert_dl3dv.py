import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import torch
from jaxtyping import Float, Int, UInt8
from PIL import Image
from torch import Tensor
from tqdm import tqdm


TARGET_SHAPES = {
    "images_8": (270, 480),
    "images_4": (540, 960),
}
FALLBACK_IMAGE_SUBDIRS = {
    "images_8": "images_4",
    "images_4": "images_2",
}
EXCLUDED_TEST_SCENES = {
    # Present in the https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark,
    # but absent from the https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark/blob/main/benchmark-meta.csv
    "0f8ac521439691fe429e9efbed8d5ded1cee35bcf52d47731fb60d5a2ff661a7",
}


@dataclass(frozen=True)
class SceneRecord:
    scene_dir: Path
    image_dir: Path


class Metadata(TypedDict):
    url: str
    timestamps: Int[Tensor, " camera"]
    cameras: Float[Tensor, "camera entry"]


class Example(Metadata):
    key: str
    images: list[UInt8[Tensor, "..."]]


def get_size(path: Path) -> int:
    """Get file or folder size in bytes."""

    return int(subprocess.check_output(["du", "-b", path]).split()[0].decode("utf-8"))


def load_raw(path: Path) -> UInt8[Tensor, " length"]:
    return torch.tensor(np.memmap(path, dtype="uint8", mode="r"))


def load_images(image_dir: Path) -> dict[int, UInt8[Tensor, "..."]]:
    """Load image files as raw bytes without decoding them."""

    return {
        int(path.stem.split("_")[-1]): load_raw(path)
        for path in image_dir.iterdir()
        if path.suffix.lower() not in [".npz"]
    }


def load_metadata(metadata_path: Path) -> Metadata:
    blender2opencv = np.array(
        [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )

    # Keep the legacy field for compatibility with existing processed chunks.
    url = str(metadata_path).split("/")[-3]
    with metadata_path.open("r") as f:
        meta_data = json.load(f)

    store_h, store_w = meta_data["h"], meta_data["w"]
    saved_fx = float(meta_data["fl_x"]) / float(store_w)
    saved_fy = float(meta_data["fl_y"]) / float(store_h)
    saved_cx = float(meta_data["cx"]) / float(store_w)
    saved_cy = float(meta_data["cy"]) / float(store_h)

    timestamps = []
    cameras = []

    for frame in meta_data["frames"]:
        timestamps.append(
            int(os.path.basename(frame["file_path"]).split(".")[0].split("_")[-1])
        )
        camera = [saved_fx, saved_fy, saved_cx, saved_cy, 0.0, 0.0]

        # DL3DV transforms are stored as Blender camera-to-world matrices.
        # The training code expects OpenCV world-to-camera matrices.
        opencv_c2w = (
            np.asarray(frame["transform_matrix"], dtype=np.float64)
            @ blender2opencv
        )
        camera.extend(np.linalg.inv(opencv_c2w)[:3].flatten().tolist())
        cameras.append(np.array(camera))

    return {
        "url": url,
        "timestamps": torch.tensor(timestamps, dtype=torch.int64),
        "cameras": torch.tensor(np.stack(cameras), dtype=torch.float32),
    }


def is_image_shape_matched(image_dir: Path, target_shape: tuple[int, int]) -> bool:
    if not image_dir.exists():
        return False

    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix != ".npz")
    if not image_paths:
        return False

    try:
        with Image.open(image_paths[0]) as image:
            width, height = image.size
    except Exception:
        return False

    return (height, width) == target_shape


def iter_scene_dirs(input_dir: Path, split: Literal["train", "test"]) -> list[Path]:
    if split == "train":
        candidates = input_dir.glob("*/*")
    else:
        candidates = input_dir.glob("*/nerfstudio")

    return sorted(path for path in candidates if path.is_dir())


def get_scene_key(scene_dir: Path, split: Literal["train", "test"]) -> str:
    return scene_dir.name if split == "train" else scene_dir.parent.name


def get_stored_key(scene_key: str, split: Literal["train", "test"]) -> str:
    return f"dl3dv_{scene_key}" if split == "train" else scene_key


def find_valid_scenes(
    input_dir: Path,
    split: Literal["train", "test"],
    img_subdir: str,
) -> list[SceneRecord]:
    target_shape = TARGET_SHAPES[img_subdir]
    valid_scenes = []

    for scene_dir in tqdm(iter_scene_dirs(input_dir, split), desc="checking scenes..."):
        scene_key = get_scene_key(scene_dir, split)
        if split == "test" and scene_key in EXCLUDED_TEST_SCENES:
            print(f"exclude extra DL3DV-Benchmark scene {scene_key}")
            continue

        image_dir = resolve_image_dir(scene_dir, img_subdir, target_shape)
        if image_dir is None:
            fallback_subdir = FALLBACK_IMAGE_SUBDIRS[img_subdir]
            print(
                f"image shape does not match for {scene_dir}; "
                f"tried {img_subdir} and {fallback_subdir}"
            )
            continue

        pose_file = scene_dir / "transforms.json"
        if not pose_file.is_file():
            print(f"cannot find pose file for {scene_dir}")
            continue

        valid_scenes.append(SceneRecord(scene_dir, image_dir))

    return valid_scenes


def resolve_image_dir(
    scene_dir: Path,
    img_subdir: str,
    target_shape: tuple[int, int],
) -> Path | None:
    image_dir = scene_dir / img_subdir
    if is_image_shape_matched(image_dir, target_shape):
        return image_dir

    fallback_subdir = FALLBACK_IMAGE_SUBDIRS[img_subdir]
    fallback_image_dir = scene_dir / fallback_subdir
    if is_image_shape_matched(fallback_image_dir, target_shape):
        print(
            f"use {fallback_subdir} for {scene_dir} because "
            f"{img_subdir} does not match target shape {target_shape}"
        )
        return fallback_image_dir

    return None


def load_excluded_train_scenes(test_index_path: Path | None) -> set[str]:
    if test_index_path is None:
        raise ValueError("--test_index_path is required when converting the train split")

    with test_index_path.open("r") as f:
        test_index = json.load(f)

    print(f"Loaded {len(test_index)} benchmark scenes from {test_index_path}")
    return set(test_index)


def write_split_index(split_dir: Path) -> None:
    index = {}
    for chunk_path in tqdm(
        sorted(split_dir.glob("*.torch")), desc=f"Indexing {split_dir.name}"
    ):
        chunk = torch.load(chunk_path, map_location="cpu")
        for example in chunk:
            index[example["key"]] = str(chunk_path.relative_to(split_dir))

    with (split_dir / "index.json").open("w") as f:
        json.dump(index, f)

    print(f"Wrote {len(index)} entries to {split_dir / 'index.json'}")


def prepare_output_split(output_dir: Path, split: Literal["train", "test"], overwrite: bool):
    split_dir = output_dir / split
    existing_chunks = list(split_dir.glob("*.torch")) if split_dir.exists() else []
    if existing_chunks and not overwrite:
        raise FileExistsError(
            f"{split_dir} already contains .torch chunks. "
            "Use --overwrite to replace them."
        )

    split_dir.mkdir(exist_ok=True, parents=True)
    if overwrite:
        for path in existing_chunks + [split_dir / "index.json", split_dir / "errors.txt"]:
            if path.exists():
                path.unlink()

    return split_dir


def convert_split(
    input_dir: Path,
    output_dir: Path,
    split: Literal["train", "test"],
    img_subdir: str,
    test_index_path: Path | None,
    target_bytes_per_chunk: int,
    overwrite: bool,
) -> None:
    split_dir = prepare_output_split(output_dir, split, overwrite)
    excluded_train_scenes = (
        load_excluded_train_scenes(test_index_path) if split == "train" else set()
    )

    print("checking all scenes...")
    valid_scenes = find_valid_scenes(input_dir, split, img_subdir)
    print("valid scenes:", len(valid_scenes))

    error_logs = []
    chunk_size = 0
    chunk_index = 0
    chunk: list[Example] = []

    def save_chunk() -> None:
        nonlocal chunk_size, chunk_index, chunk

        chunk_key = f"{chunk_index:0>6}"
        torch.save(chunk, split_dir / f"{chunk_key}.torch")

        chunk_size = 0
        chunk_index += 1
        chunk = []

    for scene_record in tqdm(valid_scenes, desc=f"Processing {split}"):
        scene_dir = scene_record.scene_dir
        image_dir = scene_record.image_dir
        scene_key = get_scene_key(scene_dir, split)
        if scene_key in excluded_train_scenes:
            print(f"scene {scene_key} in benchmark, skip.")
            continue

        num_bytes = get_size(image_dir)

        try:
            images = load_images(image_dir)
        except Exception:
            error_msg = f"---------> [ERROR] image loading error in {scene_key}, skip."
            print(error_msg)
            error_logs.append(error_msg)
            continue

        metadata_path = scene_dir / "transforms.json"
        try:
            example = load_metadata(metadata_path)
        except Exception:
            error_msg = f"---------> [ERROR] metadata loading error in {scene_key}, skip."
            print(error_msg)
            error_logs.append(error_msg)
            continue

        try:
            example["images"] = [
                images[timestamp.item()] for timestamp in example["timestamps"]
            ]
        except Exception:
            error_msg = f"---------> [ERROR] Some images missing in {scene_key}, skip."
            print(error_msg)
            error_logs.append(error_msg)
            continue

        example["key"] = get_stored_key(scene_key, split)
        chunk.append(example)
        chunk_size += num_bytes

        if chunk_size >= target_bytes_per_chunk:
            save_chunk()

    if chunk_size > 0:
        save_chunk()

    if error_logs:
        with (split_dir / "errors.txt").open("w") as f:
            f.write("\n".join(error_logs))

    write_split_index(split_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert DL3DV raw data to .torch chunks."
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        required=True,
        help="split to convert",
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="original dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="processed dataset directory",
    )
    parser.add_argument(
        "--img_subdir",
        choices=["images_4", "images_8"],
        default="images_8",
        help="image directory name in each raw scene",
    )
    parser.add_argument(
        "--test_index_path",
        type=Path,
        help="benchmark test index used to exclude overlapping train scenes",
    )
    parser.add_argument(
        "--target_bytes_per_chunk",
        type=int,
        default=int(2e8),
        help="target bytes per saved .torch chunk",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing chunks in the selected output split",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    convert_split(
        args.input_dir,
        args.output_dir,
        args.split,
        args.img_subdir,
        args.test_index_path,
        args.target_bytes_per_chunk,
        args.overwrite,
    )
