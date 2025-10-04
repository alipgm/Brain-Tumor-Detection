import tensorflow as tf
model = tf.keras.models.load_model('BrainTumor10Epochs.h5')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tf_lite_model = converter.convert()
with open('model.tflite', 'wb') as f:
    f.write(tf_lite_model)