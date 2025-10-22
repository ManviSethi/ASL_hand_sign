# import cv2
# import numpy as np
# import tensorflow as tf
# from collections import deque

# # Load your trained model with exception handling
# try:
#     model = tf.keras.models.load_model("D:\\PROJECTS\\asl\\hand_sign_detection.h5")
# except Exception as e:
#     print(f"Error loading model: {e}")
#     exit(1)

# # Define class labels
# class_labels = ['A', 'B', 'C', 'D', 'E','F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
#                 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'space', 'nothing']
# img_size = 224

# cap = cv2.VideoCapture(0)
# predictions_queue = deque(maxlen=5)  # To store last 5 predictions for smoothing
# collected_text = ""
# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Flip for natural selfie view
#     frame = cv2.flip(frame, 1)
#     h, w, c = frame.shape

#     # Preprocess the frame
#     img = cv2.resize(frame, (img_size, img_size))
#     img = img.astype('float32') / 255.0
#     img = np.expand_dims(img, axis=0)

#     # Predict
#     preds = model.predict(img)
#     pred_index = np.argmax(preds[0])
#     predictions_queue.append(class_labels[pred_index])

#     # Smoothing predictions
#     if len(predictions_queue) == predictions_queue.maxlen:
#         most_common_pred = max(set(predictions_queue), key=predictions_queue.count)
#         if most_common_pred == 'space':
#             collected_text += ' '
#         elif most_common_pred == 'del':
#             collected_text = collected_text[:-1]
#         elif most_common_pred != 'nothing':
#             collected_text += most_common_pred

#         predictions_queue.clear()  # Clear after updating text

#     # Display current prediction and collected text
#     cv2.putText(frame, f"Current: {predictions_queue[-1] if predictions_queue else ''}", (10, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#     cv2.putText(frame, f"Text: {collected_text}", (10, 80),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

#     cv2.imshow("ASL Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()


import cv2
import numpy as np
import tensorflow as tf
from collections import deque

# Load your trained model with exception handling
try:
    model = tf.keras.models.load_model("D:\\PROJECTS\\asl\\hand_sign_detection.h5")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Define class labels
class_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
                'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
                'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'space', 'nothing']
img_size = 224

# Webcam setup
cap = cv2.VideoCapture(0)

# Prediction and text variables
predictions_queue = deque(maxlen=5)
collected_text = ""
current_prediction = ""

print("Instructions:\n- Show sign in camera.\n- Press ENTER to accept letter.\n- Press 'q' to quit.\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Preprocess frame
    img = cv2.resize(frame, (img_size, img_size))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    preds = model.predict(img, verbose=0)
    pred_index = np.argmax(preds[0])
    pred_class = class_labels[pred_index]
    predictions_queue.append(pred_class)

    # Use smoothed prediction
    if len(predictions_queue) == predictions_queue.maxlen:
        current_prediction = max(set(predictions_queue), key=predictions_queue.count)

    # Draw UI
    cv2.putText(frame, f"Prediction: {current_prediction}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, f"Text: {collected_text}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, "Press ENTER to confirm, 'q' to quit", (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

    cv2.imshow("ASL Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 13:  # ENTER key
        if current_prediction == 'space':
            collected_text += ' '
        elif current_prediction == 'del':
            collected_text = collected_text[:-1]
        elif current_prediction != 'nothing':
            collected_text += current_prediction
        predictions_queue.clear()

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
