import os
import cv2
import pickle
import numpy as np
import sys


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from conf.config import CFG_DATA, CFG_MODEL, CFG_SYS
from src.data.cityflow_parser import CityFlowParser
from src.data.clip_extractor import CLIPExtractor
from src.pipelines.clip_senet import CLIP_SENet


class CachePipeline:
    def __init__(self, data_cfg, model_cfg, sys_cfg):
        self.d_cfg = data_cfg
        self.s_cfg = sys_cfg

        # Dependency Injection
        self.parser = CityFlowParser(data_cfg)
        self.extractor = CLIPExtractor(model_cfg)

        self.cache = {}

    def run(self):
        print(f"Starting Data Pipeline for Scenario: {self.d_cfg.SCENARIO}")
        self.extractor.load_model()

        offsets = self.parser.get_camera_offsets()
        scenario_path = os.path.join(self.d_cfg.ROOT_DIR, "train", self.d_cfg.SCENARIO)

        if not os.path.exists(scenario_path):
            print(f"Scenario path not found: {scenario_path}")
            return

        # Loop through c001, c002, etc.
        for cam_id in sorted(os.listdir(scenario_path)):
            cam_path = os.path.join(scenario_path, cam_id)
            if os.path.isdir(cam_path):
                offset = offsets.get(cam_id, 0.0)
                self._process_camera(cam_id, cam_path, offset)

        self._save_cache()

    def _process_camera(self, cam_id: str, cam_path: str, offset_time: float):
        print(f"Processing camera: {cam_id}")
        video_path = os.path.join(cam_path, "vdo.avi")
        gt_path = os.path.join(cam_path, "gt", "gt.txt")

        if not os.path.isfile(video_path):
            print(f"Missing video for {cam_id}. Skipping.")
            return

        # Read bounding boxes from our parser
        boxes_by_frame = self.parser.get_ground_truth(gt_path)
        cap = cv2.VideoCapture(video_path)

        cam_data = {
            "timestamps": [],
            "full_embs": [],
            "sem_embs": [],
            "vehicle_ids": [],
        }

        # SPRINT FIX: Account for the CityFlow 8 FPS trap in S03 (Camera c015)
        current_fps = 8.0 if cam_id == "c015" else float(self.d_cfg.FPS)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            if frame_id in boxes_by_frame:
                global_ts = (
                    self.d_cfg.BASE_UNIX_TIME + offset_time + (frame_id / current_fps)
                )

                for vid_id, x, y, w, h in boxes_by_frame[frame_id]:
                    # Safe cropping so OpenCV doesn't crash on edge boxes
                    y1, y2 = max(0, y), min(frame.shape[0], y + h)
                    x1, x2 = max(0, x), min(frame.shape[1], x + w)
                    crop = frame[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    # Convert BGR (OpenCV) to RGB (Model format)
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

                    # Pass through our Extractor (Real or Mock)
                    full_emb, sem_emb = self.extractor.extract(crop_rgb)

                    cam_data["timestamps"].append(global_ts)
                    cam_data["vehicle_ids"].append(vid_id)
                    cam_data["full_embs"].append(full_emb)
                    cam_data["sem_embs"].append(sem_emb)

        cap.release()

        # Optimize memory using NumPy
        cam_data["timestamps"] = np.array(cam_data["timestamps"], dtype=np.float64)
        cam_data["full_embs"] = np.array(cam_data["full_embs"], dtype=np.float32)
        cam_data["sem_embs"] = np.array(cam_data["sem_embs"], dtype=np.float32)

        self.cache[cam_id] = cam_data
        print(f"Extracted {len(cam_data['timestamps'])} features for {cam_id}.")

    def _save_cache(self):
        save_path = self.s_cfg.cache_save_path
        with open(save_path, "wb") as f:
            pickle.dump(self.cache, f)
        print(f"Pipeline Complete. Cache saved to: {save_path}")


if __name__ == "__main__":
    pipeline = CachePipeline(CFG_DATA, CFG_MODEL, CFG_SYS)
    pipeline.run()
