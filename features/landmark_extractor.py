import numpy as np


class LandmarkExtractor:
    def extract_single_hand(self, results):
        """
        Retorna un vector de 63 valores:
        21 puntos * 3 coordenadas: x, y, z.
        """
        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]

        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])

        return np.array(landmarks, dtype=np.float32)