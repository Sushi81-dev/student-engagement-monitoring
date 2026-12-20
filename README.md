# Real-time Student Engagement Monitoring

**A computer-vision system that estimates how engaged students are during a lecture, from classroom video, in real time.**

It recognises each student's facial expression with a CNN, combines it with eye-gaze cues into a *concentration index*, and turns individual scores into a live **group engagement graph** and a whole-lecture score that a teacher can use as feedback.

> MSc thesis project · MIREA – Russian Technological University · 2023
> Thesis title: *Development of a system for evaluating the effectiveness of lecture sessions*
> Supervisor: A. K. Kulikov, PhD (Department of Devices and Information-Measuring Systems)

![Demo: live engagement graph while the system processes a lecture recording](docs/demo.gif)

*Demo (time-lapse): the plot on the left updates live as the lecture video is processed. Each dot is a reading, coloured by the dominant emotion detected. The classroom video is pixelated to protect the students' privacy.*

---

## The problem

In large classes (30+ students), a lecturer can't keep track of who is following and who has switched off, and there's usually no quick, objective feedback on how a lecture went. Many university lecturers are subject experts but get little training in teaching, so they have no easy way to see which parts of a lecture lost the room.

This project explores whether a camera and machine learning can provide that feedback **automatically and in real time**.

## How it works

![System architecture](docs/architecture.png)

The system has two parts.

**Offline: model training**
1. A CNN is trained on a public facial-expression dataset (7 emotions: angry, disgust, fear, happy, neutral, sad, surprise; 48×48 grayscale).
2. The trained model is saved and loaded by the real-time system.

**Online: during the lecture**
1. **Video input:** frames from a classroom camera or a recorded lecture.
2. **Face detection:** OpenCV Haar cascade finds every face in the frame.
3. **Emotion recognition:** each face is cropped, resized to 48×48 and classified by the CNN, giving an *emotional weight*.
4. **Eye / gaze detection:** estimates whether the student is looking at the lecture, giving a *gaze weight*.
5. **Concentration index:** the two weights are combined, and each student is labelled **very engaged**, **nominally engaged** or **disengaged**.
6. **Group engagement:** over each segment of N frames, the system counts how many students are at each level. The group engagement level (GEL) for that segment is the level with the highest count.
7. **Output:** a live engagement graph and a final score for the whole lecture (the most frequent GEL across all segments).

## The emotion recognition model

I started from a 4-layer baseline CNN (see `notebooks/baseline_cnn.ipynb`) and designed a deeper network for the thesis (`models/thesis_cnn.py`).

| | Baseline | Thesis model |
|---|---|---|
| Convolutional layers | 4 | 8 (64-64 → 128-128 → 256-256 → 512-512) |
| Dense layers | 256 → 512 | 512 → 256 → 128 |
| Parameters | ≈4.5M | ≈5.9M |
| Regularisation | Dropout 0.25 | L2 (0.01) + dropout 0.2 + batch norm |
| Weight initialisation | default | He normal |
| Optimiser | Adam | Adam, learning rate 0.001 |
| Batch size | 128 | 64 |
| **Validation accuracy** | **≈62%** | **≈65–67%, peaking at ≈69%** |

For context, humans agree on the correct label for only about 65–70% of images in this type of dataset, because many expressions are ambiguous.

## Results and honest limitations

- The thesis model improved validation accuracy by about **4–7 percentage points** over the baseline.
- **Overfitting:** training accuracy reached about 80% while validation stayed around 65–67%, and validation loss stopped falling after the first epochs. Stronger augmentation or transfer learning would likely help.
- **Class imbalance:** some emotions (especially *disgust*) have very few training images, so per-class accuracy varies a lot.
- **Engagement is inferred, not measured:** the engagement levels were not yet validated against an independent ground truth such as teacher ratings, student self-reports or quiz scores.
- **Lab-style data vs real classrooms:** the dataset contains mostly frontal, well-lit faces, while real classrooms have side angles, occlusion and small faces at the back.

## Future work

- Validate the engagement score against teacher observations and student feedback.
- Use transfer learning (e.g. a pretrained ResNet or MobileNet) for better accuracy on real classroom footage.
- Add head-pose estimation as a third engagement signal.
- Look at the same idea in other settings, such as engagement signals in customer conversations.

## Repository structure

```
├── README.md
├── requirements.txt
├── docs/
│   ├── architecture.png      # system diagram
│   ├── architecture.svg
│   └── demo.gif              # privacy-safe demo (faces pixelated)
├── models/
│   └── thesis_cnn.py         # thesis CNN (8 conv layers, 5,905,863 params)
├── notebooks/
│   └── baseline_cnn.ipynb    # baseline model, with evaluation
└── src/                      # real-time engagement system
```

## Getting started

```bash
git clone https://github.com/Sushi81-dev/student-engagement-monitoring.git
cd student-engagement-monitoring
pip install -r requirements.txt

# Check the thesis model builds (prints a summary: 5,905,863 parameters)
python models/thesis_cnn.py
```

To train, download the **Face Expression Recognition** dataset from Kaggle, put its `images/` folder in `data/`, and run `notebooks/baseline_cnn.ipynb`.

## Privacy and ethics

Engagement monitoring involves filming people, so it needs care:
- Students should be told about recording and agree to it.
- The system should give feedback on **the lecture**, not grade or judge individual students.
- Recordings should be stored securely or processed live and not saved.

No real student faces are published in this repository.

## Acknowledgements

- Dataset: *Face Expression Recognition Dataset* (Kaggle), derived from FER-2013.
- The baseline notebook is adapted from a public Kaggle notebook on this dataset.
- The webcam face-detection loop in `src/realtime_engagement.py` is based on [akmadan/Emotion_Detection_CNN](https://github.com/akmadan/Emotion_Detection_CNN).
- Thanks to my supervisor, A. K. Kulikov, and the Department of Devices and Information-Measuring Systems at MIREA.

## Author

**Susmita Mukherjee**, MSc Instrumentation (Red Diploma)
Interested in applied machine learning, human behaviour signals, and customer analytics.
