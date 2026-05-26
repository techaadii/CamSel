import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import Tuple
from types import SimpleNamespace


# Import the model architecture you just added
from src.pipelines.clip_senet import CLIP_SENet


class CLIPExtractor:
    def __init__(self, model_cfg):
        self.cfg = model_cfg
        self.device = self.cfg.DEVICE
        self.model = None

        self.transform = transforms.Compose(
            [
                transforms.Resize(self.cfg.IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def load_model(self):
        print(f"Loading Vision Model from {self.cfg.WEIGHTS_PATH} to {self.device}...")

        # 1. Create the config required by your CLIP_SENet class
        senet_cfg = SimpleNamespace(
            clip_model_name="openai/clip-vit-base-patch32",
            clip_dim=512,
            feat_dim=2048,
            num_classes=576,  # Must match your checkpoint!
            device=self.device,
        )

        # 2. Instantiate the empty shell
        self.model = CLIP_SENet(senet_cfg)

        # 3. Load the state_dict (weights) into the shell
        state_dict = torch.load(self.cfg.WEIGHTS_PATH, map_location=self.device)
        self.model.load_state_dict(state_dict)

        # 4. Push to GPU and set to Eval mode
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully. Real PyTorch extraction enabled!")

    @torch.no_grad()
    def extract(self, image_crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model not loaded!")

        img = Image.fromarray(image_crop)
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        # --- REAL MODEL INFERENCE ---
        ta = self.model.backbone(tensor)
        ts = self.model.sem_module(tensor)
        ts_bn = self.model.sem_bn(ts)
        ts_prime = self.model.afem(ts_bn)
        fusion = self.model.fusion_module(ta, ts_bn)

        t = ts_prime + fusion

        full_emb = F.normalize(t, p=2, dim=1).cpu().numpy().flatten()
        sem_emb = F.normalize(ts, p=2, dim=1).cpu().numpy().flatten()

        return full_emb, sem_emb
