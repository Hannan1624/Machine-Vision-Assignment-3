"""Step 5 (detect.method: patchcore): learned-feature anomaly map instead of |image - golden|.

Course link: a pretrained neural network used only to extract features, as Lecture 14 suggests for small
datasets (we have 200 good photos per board, far too few to train a CNN), with a nearest-neighbour score (L13).

PatchCore idea (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022):
  * A CNN pretrained on ImageNet (WideResNet-50, torchvision) is used ONLY as a fixed feature extractor.
    Nothing is trained on our data - no labels, no back-propagation.
  * Every 8x8-pixel patch of an aligned image is described by the network's layer-2 + layer-3 activations
    (local texture / edge / shape, much less sensitive to lighting than raw grey levels).
  * Memory bank = the patch features of every good training part.
  * Anomaly score of a patch = distance to its nearest good patch (k-nearest-neighbour, k = 1).
    Our parts are aligned (step 4), so a patch is only compared with good patches at the same board
    position (+- `search_cells`), which is faster and stops e.g. a pin being "explained" by another pin.
  * The normal score of every position is measured leave-one-out on the good parts (mean, spread), so the
    map is in "spreads above normal" - the same unit as the k_sigma threshold of the classical step 6.
"""
from pathlib import Path

import cv2
import numpy as np

_NET = {}


def _torch():
    try:
        import torch
        import torchvision
    except ImportError as e:                      # keeps the classical pipeline usable without PyTorch
        raise RuntimeError("detect.method: patchcore needs PyTorch: "
                           "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu") from e
    return torch, torchvision


class PatchCore:
    def __init__(self, cfg):
        torch, torchvision = _torch()
        p = cfg["patchcore"]
        self.torch = torch
        self.net_px = int(p["net_input_px"])
        self.dims = int(p["feature_dims"])
        self.search = int(p["search_cells"])
        self.blur = float(p["map_blur_sigma"])
        self.normalize = bool(p.get("normalize", False))
        self.size = cfg["image_size"]
        if "net" not in _NET:
            net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").eval()
            feats = {}
            net.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o))
            net.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))
            _NET.update(net=net, feats=feats)
        self.net, self.feats = _NET["net"], _NET["feats"]
        g = torch.Generator().manual_seed(int(p.get("seed", 0)))
        # random projection 1536 -> dims (Johnson-Lindenstrauss: distances are kept, search is 6x faster)
        self.proj = torch.randn(512 + 1024, self.dims, generator=g) / self.dims ** 0.5
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.bank = self.bb = self.mu = self.sd = None

    # ------------------------------------------------------------ features
    def embed(self, bgr, M):
        """Patch features (H, W, dims) of the colour image warped with the step-4 transform M."""
        torch = self.torch
        F = torch.nn.functional
        n = self.net_px
        Ms = np.array(M, np.float32).copy()
        Ms[:, 2] *= n / bgr.shape[1]                        # same transform in the network's pixel grid
        big = cv2.resize(bgr, (n, n), interpolation=cv2.INTER_AREA if n < bgr.shape[0] else cv2.INTER_CUBIC)
        big = cv2.warpAffine(big, Ms, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x = torch.from_numpy(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            self.net((x - self.mean) / self.std)
            l2 = F.avg_pool2d(self.feats["l2"], 3, 1, 1)
            l3 = F.interpolate(F.avg_pool2d(self.feats["l3"], 3, 1, 1), size=l2.shape[-2:],
                               mode="bilinear", align_corners=False)
            return (torch.cat([l2, l3], 1)[0].permute(1, 2, 0) @ self.proj).contiguous()

    def _nn_dist(self, q, skip=None):
        """Distance of every patch of q to its nearest good patch at the same position +- search cells.
        The (small) query is shifted instead of the (big) bank; the answer is shifted back."""
        torch = self.torch
        best = torch.full(q.shape[:2], float("inf"))
        r = self.search
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                qs = torch.roll(q, shifts=(-dy, -dx), dims=(0, 1))       # qs[h, w] = q[h + dy, w + dx]
                d = (qs * qs).sum(-1)[None] + self.bb - 2 * torch.einsum("hwd,nhwd->nhw", qs, self.bank)
                if skip is not None:
                    d[skip] = float("inf")
                best = torch.minimum(best, torch.roll(d.min(0).values, shifts=(dy, dx), dims=(0, 1)))
        return best.clamp_min(0).sqrt()

    # ------------------------------------------------------------ Phase A
    def fit(self, bgrs, Ms, log=print):
        torch = self.torch
        self.bank = torch.stack([self.embed(b, M) for b, M in zip(bgrs, Ms)])
        self.bb = (self.bank * self.bank).sum(-1)
        log(f"  patchcore memory bank: {len(bgrs)} good parts x {self.bank.shape[1]}x{self.bank.shape[2]} "
            f"patches x {self.dims} features")
        loo = torch.stack([self._nn_dist(self.bank[i], skip=i) for i in range(len(self.bank))])
        self.mu, self.sd = loo.mean(0), loo.std(0).clamp_min(1e-3)

    def save(self, path):
        self.torch.save({"bank": self.bank.half(), "mu": self.mu, "sd": self.sd}, path)

    def load(self, path):
        d = self.torch.load(path)
        self.bank, self.mu, self.sd = d["bank"].float(), d["mu"], d["sd"]
        self.bb = (self.bank * self.bank).sum(-1)
        return self

    # ------------------------------------------------------------ step 5
    def anomaly_map(self, bgr, M):
        """Per-pixel anomaly score at image_size (float32): distance to the nearest good patch,
        or, with patchcore.normalize, spreads above the normal score of that position."""
        s = self._nn_dist(self.embed(bgr, M))
        if self.normalize:
            s = (s - self.mu) / self.sd
        s = cv2.resize(s.numpy().astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(s, (0, 0), self.blur) if self.blur > 0 else s


def model_path(category_dir):
    return Path(category_dir) / "patchcore.pt"
