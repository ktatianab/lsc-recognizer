import numpy as np


def normalize_landmarks(landmarks):
    """
    Normaliza los landmarks para que sean relativos a la muñeca
    y aproximadamente independientes del tamaño de la mano.
    """

    points = landmarks.reshape(21, 3)

    wrist = points[0].copy()
    points = points - wrist

    max_value = np.max(np.abs(points))

    if max_value > 0:
        points = points / max_value

    return points.flatten().astype(np.float32)