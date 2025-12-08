# TrackingApp

A real-time application for human tracking, activity heatmap generation, and special-object recognition using CLIP.

## Features
### Real-time Human Detection & Tracking

Uses YOLOv8 + ByteTrack for stable, real-time multi-object tracking.

Works directly with your webcam.

Bounding boxes are safely clamped to the current frame resolution.

### Activity Heatmap

The application builds a decaying heatmap of human presence:

- every area of the frame accumulates “activity weight” when a person is detected;

- older values gradually fade out (exponential decay);

- press Space to toggle heatmap visualization on/off.

This helps visualize where people move most frequently within the scene.

### Recognizing Special Objects via CLIP

Place images inside the reference/ folder — the app will:

- load them at startup,

- run them through OpenAI CLIP (ViT-B/32),

- compute embeddings,

- compare detected objects with reference images via cosine similarity.

This is useful for identifying specific items (helmet, bottle, bag, uniform, etc.)

### Flexible configuration

Paths are stored in the configuration file:

```
path=reference
path=another_folder
```

## How to Run
1. Install dependencies
```
pip install -r requirements.txt
```
2. Put reference images into reference/
Example:
```
reference/
  helmet.png
  bottle.jpg
  bag.png
```
3. Launch the application
```
python App/main.py
```

🎮 Controls

| Key       | Action                  |
| --------- | ----------------------- |
| **SPACE** | Toggle activity heatmap |
| **ESC**   | Close the application   |


