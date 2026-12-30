from numpy import ndarray
from typing import Union
from grandlantern.backend import np
from grandlantern.matrix.Matrix import Matrix
from copy import copy


class Dataset:
    filled_: bool

    def __init__(self):
        self.filled_ = False
        return

    def fill(self, X: Union[ndarray, Matrix], y: Union[ndarray, Matrix] = None):
        pass

    def shuffle(self):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx: Union[int, slice]):
        pass


class TableDataset(Dataset):
    X: Matrix
    y: Matrix
    
    def fill(self, X: Union[ndarray, Matrix], y: Union[ndarray, Matrix] = None):
        self.X = Matrix(X)
        if y is None:
            self.y = y
        else:
            if X.shape[0] != y.shape[0]:
                raise ValueError("X and y must have same number of samples")
            self.y = Matrix(y)
        self.filled_ = True
        return self

    def shuffle(self):
        indices = np.random.permutation(len(self))
        self.X = Matrix(self.X.value[indices])
        if self.y is not None:
            self.y = Matrix(self.y.value[indices])

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: Union[int, slice]):
        X_dict = {'X': self.X[idx]}
        if self.y is None:
            return X_dict, None
        else:
            return X_dict, self.y[idx]
        

class ImageDataset(TableDataset):
    channel_last: bool

    def __init__(self, channel_last: bool = False):
        self.channel_last = channel_last
        super().__init__()
        return

    def fill(self, X: Union[ndarray, Matrix], y: Union[ndarray, Matrix] = None):
        if (X.ndim == 3):
            if self.channel_last:
                X = X.reshape((X.shape[0], X.shape[1], X.shape[2], 1))
            else:
                X = X.reshape((X.shape[0], 1, X.shape[1], X.shape[2]))
        self.X = Matrix(X)
        if y is None:
            self.y = y
        else:
            if X.shape[0] != y.shape[0]:
                raise ValueError("X and y must have same number of samples")
            self.y = Matrix(y)
        self.filled_ = True
        return self


class SequenceDataset(TableDataset):
    def __init__(self, seq_len):
        super().__init__()
        self.seq_len = seq_len

    def _make_sequence_(self, array: Union[ndarray, Matrix]):
        array = array if isinstance(array, Matrix) else Matrix(array)
        n_seq = array.shape[0] - self.seq_len + 1
        if n_seq <= 0:
            raise ValueError("Sequence length exceeds number of samples")

        seq = Matrix.zeros(shape = (n_seq, self.seq_len) + array.shape[1:])
        for i in range(n_seq):
            seq[i] = array[i:i+self.seq_len]
        return seq

    def fill(self, X: Union[ndarray, Matrix], y: Union[ndarray, Matrix] = None):
        self.X = self._make_sequence_(X)
        if y is None:
            self.y = y
        else:
            self.y = self._make_sequence_(y)
            if X.shape[0] != y.shape[0]:
                raise ValueError("X and y must have same number of samples")
        self.filled_ = True
        return self
