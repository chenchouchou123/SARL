# SARL: Structure-Aware Representation Learning for 3D Human Pose Estimation from Point Clouds

Kefan Chen, Yong Wang, Xin Du and Mengyuan Liu · [Pattern Recognition, 2026](https://doi.org/10.1016/j.patcog.2026.113570)

SARL predicts 15 body joints from a cropped point cloud. Geometric Guide Attention (GGA) describes local neighborhoods in a geometry-derived frame. The Frequency Enhanced Point Transformer (FEPT) aggregates context at multiple spatial scales and filters features along the channels within each attention group.

## Forward pass in this repository

```mermaid
flowchart LR
    X["XYZ · 1024 points"] --> G["GGA · 24 channels"]
    X --> F["FEPT · 48 channels"]
    G --> M["Gated fusion · 48 channels"]
    F --> M
    M --> V["Point votes and segmentation"]
    X --> V
    V --> R["Joint refinement"]
    M --> R
    X --> R
    R --> P["15 joints × 3 coordinates"]
```

[The forward method](models/framework/SarL.py) passes the same XYZ coordinates to both branches. Each input point serves as a neighborhood center when the number of centers equals the point count. [GGA](models/framework/GGA.py) preserves the point order for fusion. [FEPT](models/framework/FEPT.py) performs a DCT within each group of learned channels. The frequency index describes channel variation. Connecting a particular band to skeletal structure or physical sensor noise requires separate empirical evidence. The original overview in `assets/SARL.png` is a conceptual illustration. Use the diagram above for implementation details.

<p align="center">
  <img src="./assets/GEL.png" width="45%" alt="Local point coordinates" />
  <img src="./assets/SLE.png" width="45%" alt="Channel filtering" />
</p>

![Pose examples](./assets/vis.png)

## Setup

Run the commands from the repository root. For CUDA experiments install a compatible PyTorch build, then the project dependencies, the matching PyG packages (`torch-geometric`, `torch-scatter`, `torch-cluster`) and [Point Transformer V2 pointops](https://github.com/Pointcept/PointTransformerV2). Follow the [PyG installation matrix](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for your PyTorch and CUDA versions.

```sh
python -m pip install -r requirements.txt
python -c "import pointops, torch_geometric, torch_scatter, torch_cluster"
```

GGA uses the original OpenPoints PCM neighborhood function when available and a PyTorch nearest-neighbor implementation otherwise. Record which implementation was used when comparing runs. Standalone FPS downsampling with fewer centers than input points requires OpenPoints. The default SARL path uses all 1024 points.

The regression suite can run on CPU with PyTorch 2.x, NumPy, PyYAML, SciPy, smplx and einops. Its small CPU point operations are for checking shapes and gradients. The training and evaluation commands use CUDA kernels.

```sh
python -m unittest discover -s tests -v
```

## Data and protocol

Obtain the licensed [SMPL files](https://smpl.is.tue.mpg.de/) and the original datasets. Place `SMPL_NEUTRAL.pkl` and the gender-specific SMPL models used by your sequences in `smplx_models/smpl/`. Only load trusted dataset pickles, caches and checkpoints. If your raw data are elsewhere, supply `--data-root /path/to/dataset` to both commands.

| Dataset | Default layout | Evaluation |
| --- | --- | --- |
| SLOPER4D | `Extra/sloper4d/<sequence>/<sequence>_labels.pkl` | Training sequences 002, 003, 005, 007 and 008. Hold out `seq009_running_002`. Use every valid record. |
| Human-M3 | `Extra/humanm3/{train,test}/<scene>/{pointcloud,smpl_estimated}/` | Use the provided splits. Sort annotation files and person IDs before taking one in five valid person records. |

The split and intervals follow the [LiDAR-HMR pose training](https://github.com/soullessrobot/LiDAR-HMR/blob/main/scripts/pct/train_pct.py) and [test scripts](https://github.com/soullessrobot/LiDAR-HMR/blob/main/scripts/pct/test_pct.py). [Human-M3 preprocessing](datasets/humanm3.py) follows the [baseline crop](https://github.com/soullessrobot/LiDAR-HMR/blob/main/datasets/humanm3.py). Each crop uses the 15 fitted SMPL joints to construct a box padded by 0.2 m on every side. Empty crops are skipped. These scores measure pose estimation with known person crops. SLOPER4D uses the supplied person points. Annotation-based completion is disabled during evaluation.

## Train and evaluate

```sh
python scripts/main/train.py --dataset sloper4d --cfg configs/pose_15.yaml
python scripts/main/test.py --dataset sloper4d --cfg configs/pose_15.yaml --state_dict /path/to/epoch0400.pth
```

Use `--dataset humanm3` for Human-M3. Training defaults to 400 epochs, batch size 32, Adam with learning rate 0.0005 and seed 10. Set `--epochs`, `--batch-size` or `--output` as needed. Choose an epoch budget before evaluating. Training writes checkpoints under `save_state/<dataset>/pose/<config>/<run>/` and never loads the test split. In training, `--state_dict` initializes weights only.

The [15-joint configuration](configs/pose_15.yaml) follows [LiDAR-HMR PRN](https://github.com/soullessrobot/LiDAR-HMR/blob/main/configs/pose/pose_15.yaml) for voting, refinement and vote supervision. The [previous SARL implementation](https://github.com/chenchouchou123/SARL/blob/462e1843e247e6ce3f7f644eebd4606338161fdb/models/framework/SarL.py#L427-L435) and the [PRN loss function](https://github.com/soullessrobot/LiDAR-HMR/blob/main/models/pct/pct_pose.py) excluded the prior from the optimized total. The default keeps that objective. Setting `PRIOR_LOSS: true` explicitly adds the prior and changes the training objective.

## Interpreting evaluation results

- MPJPE is mean Euclidean joint error in millimetres in the local point-cloud frame. PA-MPJPE adds per-person similarity alignment.
- PCK@100mm is the fraction of joints with error strictly below 100 mm. Older code printed this threshold statistic as mAP. All samples contribute equally, including a partial final batch.
- Forward FPS counts actual samples and excludes data loading, device transfer and metric calculation.

**Migration from the earlier release.** The standalone script previously requested sequence 007 while training held out 009. Both entries now use [one protocol](datasets/protocol.py). New scene-specific SLOPER4D caches validate their stored scene names. Human-M3 uses a separate versioned cache for sorted records. Older `train.pkl` and `test.pkl` files remain untouched. Rebuild from the raw data and rerun both methods with identical records and point sampling before comparing results. A legacy checkpoint without split metadata requires independent verification of its training scenes. These changes do not establish which data were used for a historical run.
