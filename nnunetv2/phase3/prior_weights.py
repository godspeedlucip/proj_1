"""Explicit weight acquisition and transactional, audited SSL loading."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import torch

from .config import DINO_COMMIT

DINO_REPOSITORY = "AICONSlab/3DINO-ViT"
DINO_MAPPING = "3dino_teacher_backbone_v1"

OFFICIAL_URL = 'https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class LoadReport:
    sha256: str
    key_mapping: list
    loaded: list
    missing: list
    unexpected: list
    discarded_heads: list
    buffer_whitelist: list
    loaded_parameter_fraction: float
    mapping_version: str = 'monai_ssl_swin_v1'

    kind: str = "swin"
    source: dict | None = None

    def to_dict(self):
        result = asdict(self)
        if self.kind == "swin":
            del result["kind"], result["source"]
        return result


def obtain_prior_weights(*, weights, download_official, output):
    if (weights is not None) == bool(download_official):
        raise ValueError('SSL requires exactly one of weights or explicit download_official')
    if weights is not None:
        path = Path(weights).resolve()
        if not path.is_file(): raise ValueError(f'Weights not found: {path}')
        return path
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output/'model_swinvit.pt'
    if path.exists(): raise FileExistsError(path)
    temporary = output/'model_swinvit.pt.download'
    try:
        urllib.request.urlretrieve(OFFICIAL_URL,temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    (output/'download.json').write_text(json.dumps({
        'url': OFFICIAL_URL, 'downloaded_at': datetime.now(timezone.utc).isoformat(),
        'bytes': path.stat().st_size, 'sha256': file_sha256(path)},indent=2),encoding='utf8')
    return path


def _map_key(key):
    if key.startswith('module.'): key = key[len('module.'):]
    for prefix in ('swin_vit.', 'swinViT.'):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    # The selected SSL artifact predates MONAI's MLP linear layer naming.
    key = re.sub(r'^(layers[1-4]\.0\.blocks\.\d+\.mlp)\.fc1\.', r'\1.linear1.', key)
    key = re.sub(r'^(layers[1-4]\.0\.blocks\.\d+\.mlp)\.fc2\.', r'\1.linear2.', key)
    return key


def load_ssl_weights(encoder, path, *, expected_sha256=None):
    path = Path(path)
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('SSL SHA-256 mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    source = payload.get('state_dict', payload)
    if not isinstance(source, dict): raise ValueError('Expected a state_dict mapping')
    target = encoder.swinViT.state_dict()
    parameters = dict(encoder.swinViT.named_parameters())
    mapped, mapping, discarded, unexpected = {}, [], [], []
    heads = ('rotation_head.', 'contrastive_head.', 'conv.', 'rotation_pre.', 'contrastive_pre.')
    for original, value in source.items():
        key = _map_key(original)
        if key.startswith(heads) or key in ('norm.weight','norm.bias','convTrans3d.weight','convTrans3d.bias'):
            discarded.append(original)
            continue
        if key in mapped: raise ValueError(f'SSL mapping collision: {key}')
        if key not in target:
            unexpected.append(original)
            continue
        if not isinstance(value, torch.Tensor) or value.shape != target[key].shape:
            raise ValueError(f'SSL shape mismatch: {original}')
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite SSL tensor: {original}')
        mapped[key] = value
        mapping.append({'source': original, 'target': key, 'shape': list(value.shape)})
    whitelist = [k for k in target if k.endswith('.relative_position_index') and k not in parameters]
    missing = sorted(set(target)-set(mapped)-set(whitelist))
    if missing or unexpected:
        raise ValueError(f'Incomplete SSL match: missing={missing}, unexpected={unexpected}')
    for key in whitelist:
        if key in mapped and not torch.equal(mapped[key], target[key].cpu()):
            raise ValueError(f'Deterministic buffer differs: {key}')
        mapped[key] = target[key].cpu().clone()
    # Nothing is copied until every tensor, key and buffer has passed validation.
    encoder.swinViT.load_state_dict(mapped, strict=True)
    return LoadReport(digest, mapping, sorted(mapped), [], [], sorted(discarded), whitelist, 1.0)


def _validate_dino_weights(vit, weights, sha256, source):
    if file_sha256(weights) != sha256:
        raise ValueError("3DINO SSL SHA-256 mismatch")
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("3DINO weights must be a state dictionary")
    container = "teacher" if "teacher" in payload else "flat"
    state = payload["teacher"] if container == "teacher" else payload
    if not isinstance(state, dict):
        raise ValueError("3DINO teacher must be a state dictionary")
    target = vit.state_dict()
    mapped, mapping, discarded, unexpected = {}, [], [], []
    seen = set()
    for name, tensor in state.items():
        if not isinstance(name, str):
            raise ValueError("3DINO tensor keys must be strings")
        key = name.removeprefix("module.").removeprefix("backbone.")
        if key in seen:
            raise ValueError(f"3DINO SSL mapping collision: {key}")
        seen.add(key)
        if key.startswith(("dino_head.", "ibot_head.")):
            discarded.append(name)
            continue
        if key not in target:
            unexpected.append(name)
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.shape != target[key].shape:
            raise ValueError(f"3DINO SSL shape or tensor layout mismatch: {name}")
        if tensor.is_floating_point() != target[key].is_floating_point() or tensor.is_complex():
            raise ValueError(f"3DINO SSL tensor type mismatch: {name}")
        # Validate after conversion too, to detect overflow before any copy.
        tensor = tensor.to(dtype=target[key].dtype)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite 3DINO SSL tensor: {name}")
        mapped[key] = tensor
        mapping.append({"source": name, "target": key, "shape": list(tensor.shape)})
    missing = sorted(set(target) - set(mapped))
    if missing or unexpected:
        raise ValueError(f"Incomplete 3DINO SSL match: missing={missing}, unexpected={unexpected}")
    report = LoadReport(sha256, mapping, sorted(mapped), [], [], sorted(discarded), [], 1.0,
                        DINO_MAPPING, "3dino", dict(source, container=container, bytes=weights.stat().st_size))
    return mapped, report


def prepare_prior_artifact(weights: Path, output: Path, *, kind: str = "swin",
                           revision: str = "main") -> Path:
    """Record an independently verifiable SSL file without copying fold statistics."""
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "phase3_prior_artifact_v1", "weights": str(weights),
               "sha256": file_sha256(weights), "bytes": weights.stat().st_size,
               "prepared_at": datetime.now(timezone.utc).isoformat()}
    if kind == "3dino":
        from .dino_prior import _construct_vit
        from .initialization import named_rng

        if not re.fullmatch(r"[A-Za-z0-9_.-]+", revision):
            raise ValueError("Invalid 3DINO weights revision")
        source = {"repository": DINO_REPOSITORY, "revision": revision, "code_commit": DINO_COMMIT,
                  "architecture": "vit_large_3d"}
        with named_rng(0, "prior.audit"):
            vit = _construct_vit()
        _, report = _validate_dino_weights(vit, weights, payload["sha256"], source)
        payload.update(schema_version="phase3_prior_artifact_v2", kind=kind, source=source,
                       audit=report.to_dict())
    elif kind != "swin":
        raise ValueError(f"Unsupported SSL prior kind: {kind}")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    return output


def read_prior_artifact(artifact: Path, kind: str) -> tuple[dict, Path]:
    payload = json.loads(Path(artifact).read_text(encoding="utf-8"))
    schema = payload.get("schema_version")
    if schema == "phase3_prior_artifact_v1" and payload.get("kind", "swin") == "swin":
        actual_kind = "swin"
    elif schema == "phase3_prior_artifact_v2" and payload.get("kind") == "3dino":
        actual_kind = "3dino"
        source = payload.get("source", {})
        if (source.get("repository") != DINO_REPOSITORY or source.get("code_commit") != DINO_COMMIT
                or source.get("architecture") != "vit_large_3d" or not source.get("revision")):
            raise ValueError("Unsupported 3DINO SSL artifact source")
    else:
        raise ValueError("Unsupported SSL artifact schema or kind")
    if actual_kind != kind:
        raise ValueError(f"SSL artifact kind mismatch: expected {kind}, got {actual_kind}")
    weights = Path(payload["weights"])
    if weights.stat().st_size != payload["bytes"]:
        raise ValueError("SSL artifact byte count mismatch")
    return payload, weights


def initialize_prior(network, artifact: Path) -> LoadReport:
    """Explicit new-run initialization; network construction never reads SSL files."""
    kind = network.config.prior_kind
    if network.prior is None or network.config.prior_init != "ssl":
        raise ValueError("Prior artifact is only valid for a new SSL training run")
    payload, weights = read_prior_artifact(artifact, kind)
    if kind == "3dino":
        vit = network.prior.vit_model
        mapped, report = _validate_dino_weights(vit, weights, payload["sha256"], payload["source"])
        if report.to_dict() != payload.get("audit"):
            raise ValueError("3DINO SSL artifact audit differs from verified weights")
        vit.load_state_dict(mapped, strict=True)
        return report
    return load_ssl_weights(network.prior, weights, expected_sha256=payload["sha256"])
