# Dataset preprocessing

## Downloads

| Dataset | Download | What to download |
| --- | --- | --- |
| [Argoverse 2](#argoverse-2) | [Sensor Dataset](https://www.argoverse.org/av2.html) · [Download instructions](https://argoverse.github.io/user-guide/getting_started.html) | All train, val and test archives |
| [nuScenes](#nuscenes) | [nuScenes v1.0](https://www.nuscenes.org/nuscenes#download) | Trainval and test metadata, all sensor blobs, and mini |
| [PandaSet](#pandaset) | [Kaggle mirror](https://www.kaggle.com/datasets/pz19930809/pandaset) | All 103 sequences |
| [Waymo](#waymo) | [Perception Dataset v1.4.3](https://waymo.com/open/download/) | Training, validation and testing TFRecords |

Run the Bash commands from the repository root. Each dataset uses a separate Conda environment. The converters are adapted from [drivestudio](https://github.com/ziyc/drivestudio).

The commands process every scene in each split. Labeled splits include object tracks and dynamic masks. For unlabeled splits, `--process_keys images lidar calib pose` exports only sensor data, calibration and poses.

## Argoverse 2

Save all 20 Sensor Dataset archives in `data/argoverse2/` (`train-000.tar` through `train-013.tar`, `val-000.tar` through `val-002.tar`, and `test-000.tar` through `test-002.tar`). Extract all three splits before running the converter so the SDK indexes every log.

```bash
mkdir -p data/argoverse2/raw
for archive in data/argoverse2/{train,val,test}-*.tar; do
  tar -xf "$archive" -C data/argoverse2/raw
done

conda create -n av2-preprocess python=3.12 pip -y
conda activate av2-preprocess
python -m pip install -r preprocess/requirements/argoverse2.txt

for split in train val; do
  python -m preprocess --dataset argoverse2 \
    --data_root data/argoverse2/raw/sensor \
    --split_file "preprocess/argoverse/data_list/argoverse_${split}_list.txt" \
    --target_dir "data/argoverse2/processed/$split"
done

python -m preprocess --dataset argoverse2 \
  --data_root data/argoverse2/raw/sensor \
  --split_file preprocess/argoverse/data_list/argoverse_test_list.txt \
  --target_dir data/argoverse2/processed/test \
  --process_keys images lidar calib pose
```

The [split lists](argoverse/data_list/) cover 700 training, 150 validation and 150 test logs. Each log is written to `data/argoverse2/processed/<split>/<log_uuid>/`.

## nuScenes

Save the following archives in `data/nuscenes/`. Choose the full sensor files with sweeps for 10 Hz conversion.

| Release | Archives | Scenes |
| --- | --- | --- |
| Trainval | `v1.0-trainval_meta.tgz` and all ten parts from `v1.0-trainval01_blobs.tgz` through `v1.0-trainval10_blobs.tgz` | 700 train + 150 validation |
| Test | `v1.0-test_meta.tgz` and `v1.0-test_blobs.tgz` | 150 test |
| Mini | `v1.0-mini.tgz` | 10 scenes from trainval |

Extract all archives into a shared root. The SDK expects `maps/`, `samples/`, `sweeps/`, `v1.0-trainval/`, `v1.0-test/` and `v1.0-mini/` directly under `data/nuscenes/raw/`.

```bash
mkdir -p data/nuscenes/raw
for archive in data/nuscenes/v1.0-{trainval*,test_*,mini}.tgz; do
  tar -xzf "$archive" -C data/nuscenes/raw
done

conda create -n nuscenes-preprocess python=3.12 pip -y
conda activate nuscenes-preprocess
python -m pip install -r preprocess/requirements/nuscenes.txt

python -m preprocess --dataset nuscenes --split v1.0-trainval --interpolate_N 4 \
  --data_root data/nuscenes/raw --target_dir data/nuscenes/processed

python -m preprocess --dataset nuscenes --split v1.0-test --interpolate_N 4 \
  --data_root data/nuscenes/raw --target_dir data/nuscenes/processed \
  --process_keys images lidar calib pose
```

These two commands cover all 1,000 scenes. The converter writes `data/nuscenes/processed_10Hz/trainval/` and `data/nuscenes/processed_10Hz/test/`. Use the [training IDs](nuscenes/data_list/nuscenes_train_processed.txt) and [validation IDs](nuscenes/data_list/nuscenes_val_processed.txt) to distinguish the two subsets of `trainval/`.

To process mini separately, run the trainval command with `--split v1.0-mini`. Omit `--interpolate_N 4` for the original 2 Hz keyframes under `data/nuscenes/processed/<split>/`.

## PandaSet

Extract the full archive so that `data/pandaset/raw/` directly contains the numbered sequence directories (`001/`, `002/`, …). If the archive includes an outer `PandaSet/` directory, use its contents as the raw root.

```bash
conda create -n pandaset-preprocess python=3.12 pip -y
conda activate pandaset-preprocess
python -m pip install -r preprocess/requirements/pandaset.txt

python -m preprocess --dataset pandaset \
  --data_root data/pandaset/raw --target_dir data/pandaset/processed
```

The converter follows the [sequence list](pandaset/data_list/pandaset_scenes.txt) and preserves the original IDs in `data/pandaset/processed/<sequence_id>/`.

## Waymo

Extract the Perception v1.4.3 TFRecords into `data/waymo/raw/training/`, `data/waymo/raw/validation/` and `data/waymo/raw/testing/`. Each directory should contain its `.tfrecord` files directly.

```bash
conda create -n waymo-preprocess python=3.10 pip -y
conda activate waymo-preprocess
python -m pip install -r preprocess/requirements/waymo.txt
python -m pip install --no-deps waymo-open-dataset-tf-2-11-0==1.6.0

for split in training validation; do
  python -m preprocess --dataset waymo --split "$split" \
    --data_root "data/waymo/raw/$split" --target_dir datasets/waymo_processed
done

find data/waymo/raw/testing -maxdepth 1 -name '*.tfrecord' -printf '%f\n' | \
  sed 's/\.tfrecord$//' | LC_ALL=C sort > data/waymo/testing.txt

python -m preprocess --dataset waymo --split testing \
  --data_root data/waymo/raw/testing --target_dir datasets/waymo_processed \
  --split_file data/waymo/testing.txt --process_keys images lidar calib pose
```

The [training](waymo/data_list/waymo_train_list.txt) and [validation](waymo/data_list/waymo_val_list.txt) lists select 798 and 202 segments. If both sets share one directory, pass that directory as `--data_root` for both. Keep `testing.txt` with the outputs so each numeric ID can be mapped back to its segment. Outputs are stored in `datasets/waymo_processed/<split>/<scene_id>/`.

## Scene selection

To process a subset, add `--start_idx 0 --num_scenes 10` for the first ten entries or `--scene_ids` for explicit IDs. nuScenes and Waymo use zero-based indices within a split. PandaSet uses sequence numbers. AV2 accepts log UUIDs for any split and numeric indices for training logs.

## Output format

Each scene contains `images/`, `intrinsics/`, `extrinsics/`, `lidar/`,
and `ego_pose/` or `lidar_pose/`. Annotation exports can also include `dynamic_masks/` and `instances/`.
Camera IDs 0/1/2 are front / front-left / front-right. Images use `<frame:03d>_<cam>.jpg`.

| Dataset | Extrinsics | LiDAR float32 records |
| --- | --- | --- |
| Waymo | `<cam>.txt`, camera-to-ego, native axes | 14: origin xyz, point xyz, flow xyz + class, ground, intensity, elongation, laser ID |
| nuScenes | `<frame>_<cam>.txt`, OpenCV camera-to-world | 4: xyz + intensity, LiDAR frame |
| Argoverse 2 | `<cam>.txt`, OpenCV camera-to-ego | 4: xyz + intensity, ego frame |
| PandaSet | `<frame>_<cam>.txt`, OpenCV camera-to-world | 5: xyz + intensity + laser ID, ego frame |
