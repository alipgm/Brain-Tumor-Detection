import cv2
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import numpy as np

model = tf.keras.models.load_model('BrainTumor10EpochsCategorical.h5')

image = cv2.imread('C:\\Users\\Admin\\Desktop\\Brain Tumor Detection\\pred\\pred0.jpg')
img = Image.fromarray(image)
img = img.resize((64,64))
img = np.array(img)
# print(img)

input_img = np.expand_dims(img, axis=0)
result = model.predict(input_img)
print(result)

