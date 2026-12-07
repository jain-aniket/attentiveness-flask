# Facial Emotion Recognition

A browser app that reads your facial expression live from your webcam. Frames stream to a Flask server, a face detector finds you, and a convolutional network trained from scratch in PyTorch labels the expression as one of seven emotions.

![App](docs/app.png)

## Pipeline

1. **Capture.** The browser grabs a webcam frame twice a second and sends it over Socket.IO as a base64 JPEG.
2. **Detect.** OpenCV's Haar cascade finds faces in the frame.
3. **Preprocess.** Each face is cropped, converted to grayscale and shrunk to 48×48 so it looks like the FER2013 images the model learned from.
4. **Classify.** The CNN outputs a softmax over Angry, Disgust, Fear, Happy, Sad, Surprise and Neutral.
5. **Stream back.** The annotated frame is pushed to that user's own MJPEG stream, so several people can use the app at once without seeing each other's video.

## Model

![Model architecture](docs/model.png)

A deliberately small network: two convolution and max-pool blocks followed by three fully connected layers. It has around 125k parameters and a 500 KB weights file, which kept inference fast enough to run on a free Heroku dyno with no GPU. It was trained on FER2013, about 35,000 labeled grayscale face images.

## Stack

Python, PyTorch, OpenCV, Flask, Flask-SocketIO, vanilla JS, Heroku

> The app screenshot is a render that uses an illustrated face in place of a real webcam frame. The 48×48 crop is produced from that illustration with the same preprocessing the app uses. Sources are in `docs/render/`.
