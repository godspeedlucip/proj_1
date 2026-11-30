"""Count parameters and verify the release has a strict architecture match."""
import json
import sys

import monai
import torch
from training.train_utils import create_model


def main():
    args = dict(model_name="LiteMedSAM",device="cpu",use_adapter=True,use_conv_adapter=True,
                channel_reduction=.25,update_adapter_only=True)
    release = create_model(**args,pretrained=False)
    raw = torch.load("checkpoints/CoroSAM/CoroSAM_Final_Training.pt",map_location="cpu",weights_only=True)
    params = raw.get("model",raw)
    release.load_state_dict(params,strict=True)
    base = torch.load("checkpoints/Pretrained/lite_medsam.pth",map_location="cpu",weights_only=True)
    base_params = base.get("model",base)
    loaded=release.load_state_dict(base_params,strict=False)
    print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,monai=monai.__version__,
        device="cuda" if torch.cuda.is_available() else "cpu",
        total=sum(p.numel() for p in release.parameters()),trainable=sum(p.numel() for p in release.parameters() if p.requires_grad),
        by_module={name:dict(total=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
                   for name,m in release.named_children()},
        base_missing=len(loaded.missing_keys),base_unexpected=len(loaded.unexpected_keys),
        base_missing_nonadapter=[s for s in loaded.missing_keys if "Adapter" not in s],
        release_strict=True),indent=2))


if __name__=="__main__":
    main()
