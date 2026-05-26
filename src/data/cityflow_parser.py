import os
from collections import defaultdict
from typing import Dict, List, Tuple


class CityFlowParser:
    def __init__(self, config):
        self.root = config.ROOT_DIR
        self.scenario = config.SCENARIO
        self.process_every_n = config.PROCESS_EVERY_N_FRAMES

    def get_camera_offsets(self) -> Dict[str, float]:
        """Reads cam_timestamp/SXX.txt to synchronize all cameras globally."""
        sync_file = os.path.join(self.root, "cam_timestamp", f"{self.scenario}.txt")
        offsets = {}

        if os.path.exists(sync_file):
            with open(sync_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        offsets[parts[0]] = float(parts[1])
            print(f"Loaded global time offsets for {len(offsets)} cameras.")
        else:
            print(f"Sync file missing at {sync_file}. Defaulting to 0.0s.")

        return offsets

    def get_ground_truth(self, filepath: str) -> Dict[int, List[Tuple]]:
        """Reads gt.txt and returns bounding boxes grouped by frame_id."""
        boxes_by_frame = defaultdict(list)

        if not os.path.exists(filepath):
            print(f"Ground truth file not found: {filepath}")
            return boxes_by_frame

        with open(filepath, "r") as f:
            for line in f:
                data = line.strip().split(",")

                frame_id, vid_id = int(data[0]), int(data[1])
                x, y, w, h = map(int, data[2:6])

                if frame_id % self.process_every_n != 0:
                    continue

                boxes_by_frame[frame_id].append((vid_id, x, y, w, h))

        return boxes_by_frame
