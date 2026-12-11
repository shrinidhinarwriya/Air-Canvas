"""CNN character recognition and optional A-Z dataset training."""
from pathlib import Path
import cv2
import numpy as np
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import Input, Conv2D, Dense, Dropout, Flatten, MaxPool2D
from keras.models import Sequential
from keras.optimizers import Adam
from keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent


class CharacterDetector:
    def __init__(self, train=False, loadFile=''):
        self.word_dict = {i: chr(65 + i) for i in range(26)}
        self.trainX = self.trainY = self.testX = self.testY = None
        self.createModel()
        if loadFile:
            self.loadModel(loadFile)
            print('Model loaded successfully...')
        if train:
            self.dataset()

    def loadModel(self, loadFile):
        path = Path(loadFile)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.is_file():
            raise FileNotFoundError(f'Model weights not found: {path}')
        # Load only weights: the original HDF5 optimizer/config may be outdated.
        self.model.load_weights(str(path))
        return True

    def dataset(self, path=BASE_DIR / 'A_Z Handwritten Data.csv'):
        # Training dependencies are only imported when training is requested.
        import pandas as pd
        from sklearn.model_selection import train_test_split

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Training dataset not found: {path}. It is not needed for normal recognition.')
        # The original CSV has label column 0 and 784 pixel columns.
        # Accept both a numeric header (0,1,...,784) and a headerless CSV.
        first = pd.read_csv(path, header=None, nrows=1)
        if first.shape[1] != 785:
            raise ValueError('Expected 785 CSV columns: one label and 784 pixels.')
        header = 0 if np.array_equal(first.to_numpy()[0], np.arange(785)) else None
        data = pd.read_csv(path, header=header, dtype=np.float32).to_numpy()
        labels = data[:, 0]
        if not np.isfinite(labels).all() or not np.all((labels >= 0) & (labels < 26) & (labels == np.floor(labels))):
            raise ValueError('Training labels must be integers from 0 to 25.')
        X = data[:, 1:]
        y = labels.astype(np.intp)
        train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)
        # Preserve the original model's raw pixel scale (0–255).
        self.trainX = train_x.reshape(-1, 28, 28, 1)
        self.testX = test_x.reshape(-1, 28, 28, 1)
        self.trainY = to_categorical(train_y, num_classes=26).astype(np.float32)
        self.testY = to_categorical(test_y, num_classes=26).astype(np.float32)
        print('Training data:', self.trainX.shape, self.trainY.shape)
        print('Test data:', self.testX.shape, self.testY.shape)

    def createModel(self):
        # Preserve the exact weighted layer architecture of the supplied models.
        self.model = Sequential([
            Input(shape=(28, 28, 1)),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPool2D(pool_size=(2, 2), strides=2), Dropout(0.3),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPool2D(pool_size=(2, 2), strides=2), Dropout(0.3),
            Conv2D(128, (3, 3), activation='relu', padding='valid'),
            MaxPool2D(pool_size=(2, 2), strides=2), Dropout(0.3),
            Flatten(), Dense(64, activation='relu'), Dense(128, activation='relu'),
            Dense(26, activation='softmax'),
        ])
        self.model.compile(optimizer=Adam(learning_rate=0.001),
                           loss='categorical_crossentropy', metrics=['accuracy'])
        self.reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=1, min_lr=0.0001)
        self.early_stop = EarlyStopping(monitor='val_loss', min_delta=0, patience=2, verbose=0, mode='auto')

    def train(self, epochs=1, save_path=BASE_DIR / 'model_hand_trained.keras'):
        if self.trainX is None:
            raise RuntimeError('Dataset not initialized. Call dataset() first.')
        history = self.model.fit(self.trainX, self.trainY, epochs=epochs,
                                 callbacks=[self.reduce_lr, self.early_stop],
                                 validation_data=(self.testX, self.testY))
        # Save new training results separately; never overwrite supplied weights by default.
        self.model.save(str(save_path))
        for name in ('val_accuracy', 'accuracy', 'val_loss', 'loss'):
            print(name + ':', history.history[name])
        return history

    def test(self):
        import matplotlib.pyplot as plt
        if self.testX is None or not len(self.testX):
            raise RuntimeError('Dataset not initialized. Call dataset() first.')
        count = min(9, len(self.testX))
        predictions = self.model.predict(self.testX[:count], verbose=0)
        fig, axes = plt.subplots(3, 3, figsize=(8, 9))
        for i, ax in enumerate(axes.flatten()):
            ax.axis('off')
            if i < count:
                ax.imshow(self.testX[i].reshape(28, 28), cmap='Greys')
                predicted = self.word_dict[int(np.argmax(predictions[i]))]
                actual = self.word_dict[int(np.argmax(self.testY[i]))]
                ax.set_title(f'Pred: {predicted} / True: {actual}')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def preprocess(img):
        if isinstance(img, (str, Path)):
            path = Path(img)
            if not path.is_file():
                raise FileNotFoundError(f'Image not found: {path}')
            img = cv2.imread(str(path))
        if not isinstance(img, np.ndarray) or img.size == 0:
            raise ValueError('Expected a readable, non-empty image.')
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError('Expected a uint8 BGR image with three channels.')
        # Keep the original blur, threshold and resize used with the trained CNN.
        blurred = cv2.GaussianBlur(img, (7, 7), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        processed = cv2.resize(threshold, (28, 28))
        return img, processed

    def predict(self, img, show=True, ink_mask=None):
        original, processed = self.preprocess(img)
        if ink_mask is not None:
            if ink_mask.shape != original.shape[:2] or ink_mask.dtype != np.uint8:
                raise ValueError('Ink mask must match the image dimensions and use uint8.')
            # The model was trained on monochrome letters. Treat every ink
            # colour as black before preprocessing, including green.
            monochrome = cv2.cvtColor(255 - ink_mask, cv2.COLOR_GRAY2BGR)
            _, processed = self.preprocess(monochrome)
        model_input = processed.reshape(1, 28, 28, 1).astype(np.float32)
        probabilities = np.asarray(self.model(model_input, training=False))
        letter = self.word_dict[int(np.argmax(probabilities[0]))]
        if show:
            cv2.imshow('Recognised', processed)
            preview = cv2.resize(original, (400, 440))
            cv2.putText(preview, 'Prediction: ' + letter, (20, 410),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, (30, 0, 255), 2)
            cv2.imshow('Recognised Character', preview)
        return letter
