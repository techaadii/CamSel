from dataclasses import dataclass


@dataclass
class CityFlowConfig:
    
    ROOT_DIR: str = "/home/jataayu/CamSel/data/archive" 
    SCENARIO: str = "S01"
    FPS: int = 10
    PROCESS_EVERY_N_FRAMES: int = 10 
    BASE_UNIX_TIME: float = 1704103200.0