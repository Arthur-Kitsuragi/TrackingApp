import cv2
from PIL import Image
from source.managers import WindowManager, CaptureManager
from ultralytics import YOLO
import torch
import numpy as np
from source.read_config import read_reference
import clip

class Tracker(object):
    def __init__(self):
        self.windowManager = WindowManager('TrackingApp', self.onKeyPress)
        self.captureManager = CaptureManager(cv2.VideoCapture(0), self.windowManager)
        self.templates = []
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolov8n.pt")
        self.model.to(self.device)
        self.resolution = None
        self.heatmap = None
        self.heatmap_show = False
        self.clip_model, self.preprocess = clip.load("ViT-B/32")
        self.threshold = 0.8

    def run(self):
        reference = read_reference()
        reference_embeddings = {}
        for fname in reference:
            img = cv2.cvtColor(reference[fname], cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.clip_model.encode_image(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                reference_embeddings[fname] = emb
        self.windowManager.createWindow()
        while self.windowManager.isWindowCreated:
            self.captureManager.enterFrame()
            frame = self.captureManager.frame
            if frame is not None:
                if self.resolution is None:
                    self.resolution = frame.shape[:2]
                    self.heatmap =  np.zeros((self.resolution[0], self.resolution[1]))
                results = self.model.track(frame,  tracker="bytetrack.yaml", persist=True)[0]
                #frame[:] = results.plot()
                for box in results.boxes:

                    cls_id = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    h, w = self.resolution
                    x1 = max(0, min(x1, w - 1))
                    x2 = max(0, min(x2, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    y2 = max(0, min(y2, h - 1))

                    if not self.heatmap_show:
                        obj_crop = frame[y1:y2, x1:x2]

                        obj_img = Image.fromarray(cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB))
                        tensor = self.preprocess(obj_img).unsqueeze(0).to(self.device)

                        with torch.no_grad():
                            obj_emb = self.clip_model.encode_image(tensor)
                            obj_emb = obj_emb / obj_emb.norm(dim=-1, keepdim=True)

                        best_score = -1
                        best_name = None

                        for name, ref_emb in reference_embeddings.items():
                            sim = (obj_emb @ ref_emb.T).item()  # cosine similarity
                            if sim > best_score:
                                best_score = sim
                                best_name = name


                        if best_score > self.threshold:
                            cv2.putText(frame, best_name, (x1, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, (0, 255, 0), 2)

                    if cls_id != 0:
                        continue
                    self.heatmap[y1:y2, x1:x2] += 1
                    if self.captureManager.framesElapsed % 10 == 0:
                        self.heatmap = self.heatmap * 0.95

                if self.heatmap_show:
                    heatmap_norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
                    heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
                    overlay = cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)
                    frame[:] = overlay
                else:
                    frame[:] = results.plot()
            self.captureManager.exitFrame()
            self.windowManager.processEvents()

    def onKeyPress(self, keycode):
        if keycode == 32:  # space
            self.heatmap_show = not self.heatmap_show
        elif keycode == 27:  # escape
            self.windowManager.destroyWindow()

if __name__ == '__main__':
    Tracker().run()