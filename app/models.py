import torch
import torch.nn as nn


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, in_ch=20):
        super().__init__()
        self.features = nn.Sequential(conv_block(in_ch, 32), conv_block(32, 64), conv_block(64, 128),
                                      conv_block(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def get_features(self, x):
        return self.features(x)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class LSTMNet(nn.Module):
    def __init__(self, n_features=24, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 1))

    def get_features(self, x):
        out, (h, c) = self.lstm(x)
        return h[-1]

    def forward(self, x):
        return self.head(self.get_features(x)).squeeze(1)


class GRUNet(nn.Module):
    def __init__(self, n_features=24, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 1))

    def get_features(self, x):
        out, h = self.gru(x)
        return h[-1]

    def forward(self, x):
        return self.head(self.get_features(x)).squeeze(1)


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = SmallCNN()
        self.lstm = LSTMNet()
        self.head = nn.Sequential(nn.Linear(128 + 64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, img, seq):
        a = self.cnn.get_features(img)
        b = self.lstm.get_features(seq)
        return self.head(torch.cat([a, b], dim=1)).squeeze(1)


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
