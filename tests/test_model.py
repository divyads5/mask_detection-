import os
import numpy as np
from mask_detector import build_model, preprocess_face


def test_build_and_predict():
    model = build_model()
    # create a dummy image (RGB)
    dummy = np.zeros((224, 224, 3), dtype='uint8')
    x = preprocess_face(dummy)
    pred = model.predict(x)
    # prediction should be a single value between 0 and 1
    assert pred.shape == (1, 1)
    assert 0.0 <= float(pred[0][0]) <= 1.0
