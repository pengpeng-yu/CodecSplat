# Datasets

For view synthesis experiments with Gaussian splatting, we mainly use [RealEstate10K](https://google.github.io/realestate10k/index.html) and [DL3DV](https://github.com/DL3DV-10K/Dataset) datasets. We provide the data processing scripts to convert the original datasets to pytorch chunk files which can be directly loaded with this codebase.

Expected folder structure:

```
datasets
├── DL3DV-ALL-480P
│   ├── 1K
│   │   ├── 0a1b7c20...
│   │   │   ├── images_8  # 270x480
│   │   │   └── transforms.json
│   │   └── ...
├── DL3DV-Benchmark
│   ├── 0a1b7c20...
│   │   └── nerfstudio
│   │       ├── images_8  # 270x480
│   │       └── transforms.json
│   └── ...
├── RE10K-Torch-360p
│   ├── train
│   │   ├── 000000.torch
│   │   ├── ...
│   │   └── index.json
│   └── test
│       ├── 000000.torch
│       ├── ...
│       └── index.json
├── DL3DV-ALL-480P-Processed
│   ├── train
│   │   ├── 000000.torch
│   │   ├── ...
│   │   └── index.json
│   └── test -> ../DL3DV-Benchmark-480P-Processed/test
└── DL3DV-Benchmark-480P-Processed
    └── test
        ├── 000000.torch
        ├── ...
        └── index.json
```

It's recommended to create a symbolic link from `YOUR_DATASET_PATH` to `datasets` using
```
ln -s YOUR_DATASET_PATH datasets
```

Or you can specify your dataset path with `dataset.roots=[YOUR_DATASET_PATH]` in the config.

## RealEstate10K

For experiments on RealEstate10K, we primarily follow [pixelSplat](https://github.com/dcharatan/pixelsplat) and [MVSplat](https://github.com/donydchen/mvsplat) to train and evaluate on the 256x256 resolution.

Please refer to [pixelSplat repo](https://github.com/dcharatan/pixelsplat?tab=readme-ov-file#acquiring-datasets) for acquiring the processed 360p (360x640) dataset. Alternatively, a processed RealEstate10K 360p torch-format dataset is available from [lhmd/re10k_torch](https://huggingface.co/datasets/lhmd/re10k_torch).

If you would like to train and evaluate on the high-resolution RealEstate10K dataset, you will need to download the 720p (720x1280) version. Please refer to [here](https://github.com/yilundu/cross_attention_renderer/tree/master/data_download) for the downloading script. Note that the script by default downloads the 360p videos, you will need to modify the`360p` to `720p` in [this line of code](https://github.com/yilundu/cross_attention_renderer/blob/master/data_download/generate_realestate.py#L137) to download the 720p videos.

After downloading the 720p dataset, you can use the scripts [here](https://github.com/dcharatan/real_estate_10k_tools/tree/main/src) to convert the dataset to the desired format in this codebase.

## DL3DV

For experiments on DL3DV, we primarily train and evaluate at a resolution of 256×448.

For the test set, we use the [DL3DV-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) split, which contains 140 scenes for evaluation. You can use [src/scripts/convert_dl3dv.py](src/scripts/convert_dl3dv.py) to convert the test set and generate its `index.json`:

```bash
python src/scripts/convert_dl3dv.py \
  --split test \
  --input_dir /path/to/DL3DV-Benchmark \
  --output_dir datasets/DL3DV-Benchmark-480P-Processed \
  --img_subdir images_8
```

For the training set, we use the [DL3DV-480p](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) dataset (270x480 resolution), where the 140 scenes in the test set are excluded during processing the training set:

```bash
python src/scripts/convert_dl3dv.py \
  --split train \
  --input_dir /path/to/DL3DV-ALL-480P \
  --output_dir datasets/DL3DV-ALL-480P-Processed \
  --img_subdir images_8 \
  --test_index_path datasets/DL3DV-Benchmark-480P-Processed/test/index.json
```

If you would like to train and evaluate on the high-resolution DL3DV dataset, you will need to download the [DL3DV-960P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P) version (540x960 resolution). Simply follow the same procedure for data processing, but update the `images_8` folder to `images_4`.

Please follow the [DL3DV license](https://github.com/DL3DV-10K/Dataset/blob/main/License.md) if you use this dataset in your project and kindly [reference the DL3DV paper](https://github.com/DL3DV-10K/Dataset?tab=readme-ov-file#bibtex).
