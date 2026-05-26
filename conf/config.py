import os
import torch
from dataclasses import dataclass


@dataclass
class CityFlowConfig:
    ROOT_DIR: str = "/home/jataayu/CamSel/data/archive"
    SCENARIO: str = "S01"
    FPS: int = 10
    PROCESS_EVERY_N_FRAMES: int = 10
    BASE_UNIX_TIME: float = 1704103200.0


@dataclass
class ModelConfig:
    WEIGHTS_PATH: str = "/home/jataayu/CamSel/data/best_model.pth"
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE: tuple = (224, 224)


@dataclass
class SystemConfig:
    OUTPUT_DIR: str = "data/cache"

    @property
    def cache_save_path(self) -> str:
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        
        return os.path.join(self.OUTPUT_DIR, f"cityflow_{CFG_DATA.SCENARIO}_cache.pkl")


CFG_DATA = CityFlowConfig()
CFG_MODEL = ModelConfig()
CFG_SYS = SystemConfig()
