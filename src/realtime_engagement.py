"""
Real-time monitoring: detects faces in the camera feed, classifies emotions and plots a live 'Student Interest Over Time' graph.

Code from the MSc thesis "Development of a system for evaluating the
effectiveness of lecture sessions" (MIREA, 2023), Appendix F.

The webcam face-detection loop is based on akmadan/Emotion_Detection_CNN
(https://github.com/akmadan/Emotion_Detection_CNN). The live interest graph
and engagement tracking are my own additions.
"""

from keras.models import load_model
from time import sleep
from keras.utils import img_to_array
from keras.preprocessing import image
import cv2
import numpy as np
import matplotlib.pyplot as plt

face_classifier = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")
classifier = load_model(r"model.h5")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
emotion_colors = ["red", "green", "blue", "orange", "purple", "pink", "black"]

cap = cv2.VideoCapture(0)

plt.ion()
fig, ax = plt.subplots()

avg_line = None  # Initialize average line
avg_emotions_list = []  # Initialize list to store average emotions

while True:
    _, frame = cap.read()
    labels = []
    emotions = []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        roi_gray = gray[y : y + h, x : x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi)[0]
            label = emotion_labels[prediction.argmax()]
            labels.append(prediction.argmax())  # Add detected emotion to list of labels
            label_position = (x, y)
            cv2.putText(
                frame,
                label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            emotions.append(prediction)  # Add detected emotions to list of emotions

        else:
            cv2.putText(
                frame, "No Faces", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )

    if len(labels) > 0:  # Only plot if faces were detected
        emotions = np.array(emotions)
        non_zero_emotions = emotions[
            np.nonzero(emotions)
        ]  # Filter out 0 interest values
        if len(non_zero_emotions) > 0:
            avg_emotions = np.mean(
                non_zero_emotions, axis=0
            )  # Calculate average emotion value for all detected faces
            # if len(avg_emotions_list) > 0:   # Only plot line if there are previous average emotions
            #     ax.plot([len(avg_emotions_list) - 1, len(avg_emotions_list)], [avg_emotions_list[-1], np.mean(avg_emotions)], color='k')
            avg_emotions_list.append(
                np.mean(avg_emotions)
            )  # Add current average emotion to list of average emotions
            # if avg_line is not None:
            #     avg_line.remove()   # Remove previous average line
            # avg_line = ax.axhline(y=avg_emotions_list[-1], color='k', linestyle='--')   # Plot new average line at current average emotion
            for i in range(
                len(emotion_labels)
            ):  # Plot line graph for each emotion detected
                j = emotion_labels.index(label)
                ax.plot(
                    len(avg_emotions_list) - 1,
                    emotions[-1][j],
                    color=emotion_colors[j],
                    marker="o",
                    markersize=3,
                )
            ax.set_title("Student Interest Over Time")
            ax.set_xlabel("Time")
            ax.set_ylabel("Interest")
            plt.ylim(
                0, 1
            )  # Set y-axis limits to 0 and 1 to remove 0 interest distortion
            fig.canvas.draw()
            plt.pause(0.05)  # Pause to allow plot to update

    cv2.imshow("Emotion Detector", frame)
    plt.title("model accuracy")
    plt.ylabel("accuracy")
    plt.xlabel("epoch")
    plt.legend(["train"], loc="upper left")
    plt.show()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
