import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = (Path(__file__).resolve().parents[2]
        / "third_party" / "Zero-DCE" / "Zero-DCE_code")


def _load_model_module():
    spec = importlib.util.spec_from_file_location("zdce_model", REPO / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LowLightEnhancer:
    def __init__(self, max_side=640):
        self.max_side = max_side
        self.net = _load_model_module().enhance_net_nopool()
        state = torch.load(REPO / "snapshots" / "Epoch99.pth", map_location="cpu")
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def enhance(self, img):
        """PIL image in, enhanced PIL image out (CPU)."""
        img = img.convert("RGB")
        w, h = img.size
        s = self.max_side / max(w, h)
        if s < 1:                       # shrink big frames so CPU stays fast
            img = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0)
        _, enhanced, _ = self.net(x)    # original Zero-DCE returns 3 outputs
        arr = enhanced.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
        return Image.fromarray((arr * 255).astype(np.uint8))
