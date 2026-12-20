# Source code

`realtime_engagement.py` is the real-time system from the thesis (Appendix Е). It reads the camera feed, detects each student's face, classifies their emotion with the trained CNN, and draws the live **Student Interest Over Time** graph shown in the demo.

## Running it

1. Build and train the emotion model from [`models/thesis_cnn.py`](../models/thesis_cnn.py) (or the baseline notebook) and save it as `model.h5` in this folder.
2. Copy `haarcascade_frontalface_default.xml` from OpenCV (`cv2.data.haarcascades`) into this folder.
3. Run:

```bash
python realtime_engagement.py   # uses the webcam; press q to quit
```

Trained model files (`*.h5`) and classroom recordings are not included in the repository.

The webcam face-detection loop is based on [akmadan/Emotion_Detection_CNN](https://github.com/akmadan/Emotion_Detection_CNN); the live interest graph and engagement tracking are my own additions.
