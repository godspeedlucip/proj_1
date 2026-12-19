"""Audit the active 400_6 split against its acquisition and pre-cleanup records."""
import json
import hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_PROJECT = REPO.parent.parent if REPO.parent.name == 'model_networks' else REPO
SHAS = dict(on='367289f5504d707bbe9ac2dcdd90d58a52bb0920d552b85c58773f7fb36c4a1a',
            off='a13f9b7b92dcce0dc273bedd9d36aa210aa326260043dc23f58a36c0eee6ed6b')
N = 1056
CROP = (320, 192)


def configure(project=None, store=None, run_dir=None, report_dir=None):
    """Resolve the CLI paths before importing any data, training or evaluation modules."""
    global PROJECT, STORE, ROOT, OUT, DATA, MANIFEST, ORIGINAL, OLD, MM
    PROJECT = Path(project or DEFAULT_PROJECT).resolve()
    # The original workstation splits the workspace and archived artifacts across mounts.
    archive = PROJECT / 'archive'
    if PROJECT.is_relative_to('/data1'):
        archive = Path('/data2') / PROJECT.relative_to('/data1')
    STORE = Path(store or archive).resolve()
    ROOT = Path(run_dir or PROJECT / 'model_outputs/models/phase2_nnunet/paired_4006_v1').resolve()
    default_out = ROOT / 'report' if run_dir else PROJECT / 'test_results/phase2_paired_4006_v1'
    OUT = Path(report_dir or default_out).resolve()
    DATA = (PROJECT / 'training_data/training/generated/phase1_400_6').resolve()
    MANIFEST = STORE / 'phase2_400_6/manifest.json'
    ORIGINAL = PROJECT / 'test_results/cq500_cleanup_20261207/manifest_backups/data2/phase2_400_6/manifest.json'
    OLD = STORE / 'phase2_400_6_mask_to_depth_v1'
    MM = PROJECT / 'training_data/training/nnunet/phase2/Dataset505_Phase14002PredictedMarkers'


configure()


def plan():
    """Build the 400_6 refiner without reading the dataset or a scout checkpoint."""
    widths = [24, 48, 96, 160, 192]
    levels = len(widths)
    return {
        "patch_size": list(CROP),
        "architecture": {
            "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": {
                "n_stages": levels,
                "features_per_stage": widths,
                "conv_op": "torch.nn.modules.conv.Conv2d",
                "kernel_sizes": [[3, 3] for _ in widths],
                "strides": [[1, 1]] + [[2, 2] for _ in widths[1:]],
                "n_conv_per_stage": [2] * levels,
                "n_conv_per_stage_decoder": [2] * (levels - 1),
                "conv_bias": True,
                "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
                "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
            },
            "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
        },
    }


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def weight(arm):
    return OLD / 'joint/runs' / arm / 'checkpoint_best.pt'


def local_row(row):
    """Remap archived absolute data paths without modifying signed experiment inputs."""
    result = row.copy()
    for key in ('image', 'mask'):
        parts = Path(row[key]).parts
        tail = parts[parts.index('phase1_400_6') + 1:]
        if not tail or '..' in tail:
            raise ValueError(row[key])
        result[key] = str(DATA.joinpath(*tail))
    return result


def rows(split):
    if digest(MANIFEST) != read(ROOT / 'audit.json')['manifest']:
        raise RuntimeError('400_6 manifest changed')
    return [local_row(r) for r in read(MANIFEST)['rows'] if r['split'] == split]


def metadata(row):
    path = Path(row['image']).parents[2] / 'marker_metadata' / f"{row['view']:03d}.json"
    return read(path)


def load_view(row):
    im = Path(row['image'])
    paths = im, row['mask'], im.parents[1] / 'implant_smoothed' / im.name
    return tuple(tifffile.imread(p, maxworkers=1) for p in paths)


def check(row):
    x, y, d = load_view(row)
    if (any(a.dtype != np.float32 or a.shape != (N, N) or not np.isfinite(a).all()
            for a in (x, y, d)) or not ((y == 0) | (y == 1)).all()
            or d.min() < 0 or not (d[y > 0] > 0).all() or y.sum() < 300):
        raise ValueError(row['image'])
    m = metadata(row)
    pts = np.array(row['points'])
    rc = np.asarray(m['marker_pixels_rc'])
    centers = np.array(m['marker_centers_rc'])[:, ::-1]
    err = np.linalg.norm(pts[:, None] - centers[None], axis=-1).min(1).max()
    if (len(centers) != 2 or m['angle_deg'] != row['angle'] or m['view_index'] != row['view']
            or not (y[tuple(rc.T)] == 1).all() or not 0 <= err < 4):
        raise ValueError((row['image'], err))
    return float(err)


def audit():
    cfg = read(DATA / 'phase1/dataset_config.json')
    curve = digest(PROJECT / 'test_results/phase1_400_6_calibration_20261203/curve.json')
    assert cfg['head_calibration_sha256'] == digest(DATA / 'phase1/head_calibration.json') == curve
    assert [cfg[k] for k in ('stent_mu','marker_mu','implant_blur_sigma_px','head_zoom')] == [.1505,1.1103,.55,1.05]
    assert read(DATA / 'phase1/wide_verification.json')['passed']
    active = read(MANIFEST)['rows']
    assert digest(ORIGINAL) == '1fd8535818921540c8e2fdd71e6c88053624e156e6783acc94804437d9136da0'
    orig = read(ORIGINAL)['rows']
    assert [r for r in orig if r['case'] not in {x['case_id'] for x in cfg['excluded_cases']}] == active
    active = [local_row(r) for r in active]
    assert all(digest(weight(a)) == SHAS[a] for a in SHAS)
    physical = read(DATA / 'phase1/physical_manifest.json')
    folds = physical['folds']['fold_0']
    assert {s:len(ids) for s,ids in folds.items()} == {'train':286,'val':40,'test':81}
    assert len(set(sum(folds.values(), []))) == 407
    lookup = {(r['case'], r['view']):r for r in active}
    assert len(active) == len(lookup) == 12210
    for c in physical['cases']:
        name = c['case_id']
        split = c['metadata']['source_split']
        assert name in folds[split] and len(c['views']) == 30
        for i,v in enumerate(c['views']):
            r = lookup[name, i]
            assert i == v['view_id'] and r['angle'] == v['angle_deg'] == (i+1)*10
            assert r['split'] == split and r['series'] == c['metadata']['stent_series']
            for key, src in [('image','projection_path'),('mask','mask_path')]:
                path = (DATA / 'phase1' / v[src]).resolve()
                assert path.is_relative_to(DATA) and str(path) == r[key]
            p = np.array(r['points'])
            assert p.shape == (2,2) and (p >= 0).all() and (p < N).all() and r['points'] == v['marker_xy']
    print('Verified manifests, checkpoints, calibration, 407 unique cases. Reading all TIFFs...',flush=True)
    errs = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,e in enumerate(pool.map(check, active), 1):
            errs.append(e)
            if i % 600 == 0:
                print('Decoded',i,flush=True)
    info = dict(manifest=digest(MANIFEST), original_manifest=digest(ORIGINAL), weights=SHAS,
                frozen_sources={f:digest(HERE/f) for f in ('scout.py','alignment.py','detector.py')},
                curve=curve,
                cases=cfg['cases_by_split'], counts=Counter(r['split'] for r in active),
                decoded_tiffs=3*len(errs), marker_metadata=len(errs), max_pair_error_px=max(errs),
                test_series=Counter(r['series'] for r in active if r['split']=='test' and r['view']==0))
    write(ROOT/'audit.json',info)
    print(info,flush=True)


def verify_geometry():
    """Confirm legacy Siddon references share the same 3D implant and detector."""
    depth_dir = MM
    source = PROJECT/'training_data/training/generated/phase1_400_2'
    original = read(depth_dir/'manifest.json')
    checks = []
    for r in rows('test'):
        if r['view'] != 0:
            continue
        folder = Path(r['image']).parents[2]
        parent = source / folder.relative_to(DATA)
        assert r['case'] in original['fold']['test']
        h = digest(folder/'stent_patch.nii.gz')
        assert h == digest(parent/'stent_patch.nii.gz')
        old,cur = read(parent/'projection.json'),read(folder/'projection.json')
        keys = ('sample','split','stent_series','marker_centres_ijk','angles_deg',
                'implant_tigre_offOrigin_mm','target_affine','upright','head_shape_xyz')
        assert all(old[k] == cur[k] for k in keys)
        receipt = read(depth_dir/'depth'/r['case']/'receipt.json')
        assert len(receipt['samples'])==30
        checks.append(dict(case=r['case'],stent_patch_sha256=h))
    assert len(checks)==81
    write(ROOT/'mm_reference.json',dict(source_manifest=digest(depth_dir/'manifest.json'),
            definition=original['depth_definition'],checked=checks))
    print(len(checks),'held-out implants and projection geometries match.')
