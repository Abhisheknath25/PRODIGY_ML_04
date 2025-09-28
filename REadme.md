✋ Hand Gesture Recognition

A deep learning-based hand gesture recognition system using Python, TensorFlow, and OpenCV for intuitive Human-Computer Interaction (HCI) and gesture-based control.

📂 Dataset

We used the LeapGestRecog dataset which contains 10 different gestures from multiple users.

🔗 Download Dataset (LeapGestRecog)

Your dataset folder structure should look like this:

dataset/
   gesture1/
      user1/
         img1.jpg
         img2.jpg
      user2/
         img3.jpg
   gesture2/
      user1/
         img4.jpg
   ...
🚀 Features
Works with custom datasets (multi-gesture, multi-user)

Uses Transfer Learning (MobileNetV2) for fast + accurate classification

Supports real-time hand gesture prediction using OpenCV

Visualizes accuracy & loss curves for training

Easily extendable to more gesture classes

🛠️ Tech Stack
Python 3.10+

TensorFlow / Keras

OpenCV

Matplotlib

▶️ How to Run
Clone this repo:

bash
git clone https://github.com/Abhisheknath25/Hand-Gesture-Recognition.git
cd Hand-Gesture-Recognition
Install dependencies:



pip install -r requirements.txt
Train the model:


python hand_gesture_recognition.py
Test with real-time camera input:

bash
python real_time_test.py
🌟 Applications
🤖 Human-Computer Interaction

🎮 Gesture-based gaming

🖥️ Virtual mouse/keyboard

🏥 Assistive technology








