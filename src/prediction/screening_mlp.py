"""The trained 19-input neural network, in the form the model registry loads."""
import numpy as np
import torch
from torch import nn


def network(width):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(.2),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))


class ScreeningMLP:
    def __init__(self, columns, preprocessor, state):
        self.columns = list(columns)
        self.preprocessor = preprocessor
        self.model = network(state["0.weight"].shape[1])
        self.model.load_state_dict(state)
        self.model.eval()

    def predict_proba(self, frame):
        values = self.preprocessor.transform(frame[self.columns].astype(float)).astype(np.float32)
        with torch.inference_mode():
            scores = np.concatenate([torch.sigmoid(self.model(batch)).flatten().numpy().astype(float)
                                     for batch in torch.from_numpy(values).split(8192)])
        return np.column_stack([1 - scores, scores])
