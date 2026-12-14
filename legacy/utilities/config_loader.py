import os
from pathlib import Path
from omegaconf import OmegaConf

def load_config(name="config.yaml"):
    # Moved to legacy/utilities/ (Step 3). parents[0]=utilities, parents[1]=legacy,
    # parents[2]=repository root. Configs stay at <root>/configs/ (not moved in
    # Step 3); the filename and loader behavior are unchanged.
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / name

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(cfg)
    return cfg
