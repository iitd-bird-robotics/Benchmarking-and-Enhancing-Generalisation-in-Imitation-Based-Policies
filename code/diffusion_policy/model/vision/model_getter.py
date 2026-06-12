import torch
import torchvision

def get_resnet(name, weights=None, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    weights: "IMAGENET1K_V1", "r3m"
    """
    # load r3m weights
    if (weights == "r3m") or (weights == "R3M"):
        return get_r3m(name=name, **kwargs)

    func = getattr(torchvision.models, name)
    resnet = func(weights=weights, **kwargs)
    resnet.fc = torch.nn.Identity()
    return resnet

def get_r3m(name, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    """
    import r3m
    r3m.device = 'cpu'
    model = r3m.load_r3m(name)
    r3m_model = model.module
    resnet_model = r3m_model.convnet
    resnet_model = resnet_model.to('cpu')
    return resnet_model

def get_grounding_dino(
    name="groundingdino_swint_ogc",
    config_path=None,
    checkpoint_path=None,
    backbone_only=False,
    device="cpu",
    **kwargs,
):
    try:
        from groundingdino.util.slconfig import SLConfig
        from groundingdino.util.utils import clean_state_dict
        from groundingdino.models import build_model
    except ImportError as e:
        raise ImportError(
            "groundingdino is not installed. "
            "Run: pip install groundingdino-py  "
            "or: pip install git+https://github.com/IDEA-Research/GroundingDINO.git"
        ) from e

    # ── resolve default config / checkpoint paths ──────────────────────────
    _CONFIGS = {
        "groundingdino_swint_ogc":
            "groundingdino/config/GroundingDINO_SwinT_OGC.py",
        "groundingdino_swinb_cogcoor":
            "groundingdino/config/GroundingDINO_SwinB_cogcoor.py",
    }
    _CHECKPOINTS = {
        "groundingdino_swint_ogc":     "groundingdino_swint_ogc.pth",
        "groundingdino_swinb_cogcoor": "groundingdino_swinb_cogcoor.pth",
    }

    if config_path is None:
        config_path = _CONFIGS.get(name)
        if config_path is None:
            raise ValueError(
                f"Unknown model '{name}'. Pass config_path explicitly, "
                f"or choose from: {list(_CONFIGS)}"
            )

    if checkpoint_path is None:
        checkpoint_path = _CHECKPOINTS.get(name)

    # ── build model ────────────────────────────────────────────────────────
    args = SLConfig.fromfile(config_path)
    args.device = device
    model = build_model(args)

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(
            clean_state_dict(checkpoint.get("model", checkpoint)),
            strict=False,
        )

    model = model.to(device)
    model.eval()

    if backbone_only:
        # Returns the Swin Transformer — same interface as get_resnet()
        return model.backbone

    return model