# Mini Quick, Draw! - Hand-Drawn Sketch Recognition Game

## Project Overview

This project is a mini version of Google's Quick, Draw! game, developed using Python, a custom Convolutional Neural Network (CNN), and Flask.

The application allows users to draw objects on a digital canvas and uses a self-trained CNN model to predict what they have drawn.

For the dataset, 15 different object classes were selected, with 1,500 images collected for each class, resulting in a dataset of 22,500 images.

A custom CNN architecture was designed and trained on this dataset to recognize hand-drawn sketches. The trained model was then integrated into a Flask web application to provide an interactive drawing and prediction experience.

## Features

- **Interactive Drawing Canvas:** Users can draw objects directly on the web interface.
- **15 Object Classes:** Recognizes sketches belonging to 15 different categories.
- **Custom CNN Model:** Uses a self-designed Convolutional Neural Network trained from scratch.
- **Dataset:** Trained using 22,500 images, with 1,500 images per class.
- **Real-Time Prediction:** Predicts the drawn object using the trained CNN model.
- **Flask Web Application:** Provides a web-based interface for drawing and displaying predictions.
- **User-Friendly Interface:** Simple and interactive design for an enjoyable drawing experience.

## Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – Used for building and training the CNN model (if applicable).
- **CNN (Convolutional Neural Network)** – Custom deep learning architecture for sketch classification.
- **Flask** – Backend web framework.
- **HTML** – Structure of the web interface.
- **CSS** – Styling and layout of the application.
- **JavaScript** – Handles drawing canvas interactions and communication with the backend.
- **NumPy** – Numerical operations and data processing.
- **Matplotlib** – Data visualization and training performance analysis (if applicable).

## Dataset

The dataset was collected from Google's Quick, Draw! dataset.

- **Number of Classes:** 15
- **Images per Class:** 1,500
- **Total Images:** 22,500

The dataset contains hand-drawn sketches representing different object categories.

Each image was processed and prepared before being used to train the CNN model.

## Model Architecture

A custom Convolutional Neural Network (CNN) was developed and trained for sketch classification.

The model learns visual patterns and features from hand-drawn images to distinguish between the 15 object categories.

The general CNN workflow includes:

1. Input Layer – Receives the processed sketch image.
2. Convolutional Layers – Extracts important visual features.
3. Activation Functions – Introduces non-linearity into the network.
4. Pooling Layers – Reduces spatial dimensions while retaining important features.
5. Fully Connected Layers – Performs classification based on extracted features.
6. Output Layer – Predicts the probability of each of the 15 classes.

## How It Works

1. The user opens the web application in a browser.
2. The user draws an object on the provided canvas.
3. The drawing is captured and sent to the Flask backend.
4. Flask processes the drawing and prepares it for prediction.
5. The processed image is passed to the trained CNN model.
6. The CNN predicts the most likely object category.
7. The predicted class is returned to the frontend.
8. The prediction is displayed to the user.
9. If correct point is given
