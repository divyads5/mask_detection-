import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def build_model(input_shape=(224, 224, 3)):
    """Builds a small transfer-learning model based on MobileNetV2.

    Returns a compiled Keras model that outputs a single value (sigmoid) for binary mask/no-mask.
    """
    baseModel = MobileNetV2(weights="imagenet", include_top=False,
                            input_tensor=Input(shape=input_shape))

    x = baseModel.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.25)(x)
    predictions = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=baseModel.input, outputs=predictions)

    # Freeze base model layers
    for layer in baseModel.layers:
        layer.trainable = False

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def preprocess_face(face, target_size=(224, 224)):
    """Resize, convert to array and preprocess a face ROI for prediction."""
    from PIL import Image

    if isinstance(face, np.ndarray):
        img = Image.fromarray(face)
    else:
        img = face

    img = img.resize(target_size)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr


def predict_mask(face_image, model):
    """Return probability of wearing a mask (0..1).

    face_image may be a PIL.Image or numpy array (HWC, uint8).
    """
    x = preprocess_face(face_image)
    prob = model.predict(x)
    # model predicts sigmoid in [0,1]
    return float(prob[0][0])
