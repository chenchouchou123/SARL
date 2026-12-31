"""LiDAR-HMR pose splits shared by training and standalone evaluation."""

SLOPER_TRAIN = ("seq002_football_001", "seq003_street_002", "seq005_library_002",
                "seq007_garden_001", "seq008_running_001")
SLOPER_TEST = ("seq009_running_002",)
INTERVAL = {"sloper4d": 1, "humanm3": 5}


def split_scenes(training):
    overlap = set(SLOPER_TRAIN).intersection(SLOPER_TEST)
    if overlap:
        raise ValueError(f"Train/test overlap: {sorted(overlap)}")
    return SLOPER_TRAIN if training else SLOPER_TEST


def check_scenes(records, requested, cache_path):
    actual = [scene["scene_name"] for scene in records]
    if actual != list(requested):
        raise ValueError(f"Scene mismatch in {cache_path}: expected {list(requested)}, "
                         f"found {actual}. Move the stale cache aside and rebuild it.")
    return actual


def build_dataset(name, root, training):
    options = dict(root_folder=str(root), dataset_path=str(root), is_train=training,
                   device="cuda", fix_pts_num=True, augmentation=training,
                   interval=INTERVAL[name])
    if name == "sloper4d":
        from .sloper4d import SLOPER4D_Dataset
        data = SLOPER4D_Dataset(scene_list=split_scenes(training), return_smpl=True,
                                return_torch=False, **options)
        scenes = check_scenes(data.scene_data_list, split_scenes(training), root)
        print("SLOPER4D scenes:", ", ".join(scenes))
    else:
        from .humanm3 import HumanM3_Dataset
        data = HumanM3_Dataset(return_torch=True, **options)
        print("Human-M3: single-person crops from SMPL annotations, 0.2 m padding")
    if len(data) == 0:
        raise ValueError(f"No usable samples for {name} under {root}")
    print(f"{name}: {len(data)} samples, interval {data.interval}")
    return data
