import math
from numpy import ndarray
from typing import Tuple, List, Union
from abc import ABC, abstractmethod
from grandlantern.backend import np
from grandlantern.matrix.Matrix import Matrix
from .activation.Activation import ActivationFunction, Linear, Sigmoid, Tanh
from .regularizers.Regularizers import BaseRegularizer

EPS = 1e-5
NEG = -1e9

class Layer(ABC):
    """
    Layer class for neural network usage.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        parameters (List[Matrix]): Layer parameters to compute by backprop optimization
        regularizer (BaseRegularizer): Layer regularizer to give parameter penalty
        initialized_ (bool): Flag of layer parameter initialization
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    parameters: List[Matrix]
    regularizer: BaseRegularizer
    initialized_: bool

    def __init__(self):
        """
        Layer class for neural network usage.
        """
        self.initialized_ = False
        self.parameters = []
        self.regularizer = BaseRegularizer()

    def initialize_weights(self, input_shape: Union[int, Tuple[int, ...], List[int]], **kwargs):
        """
        Method for layer parameter initialization. Always use `super().initialize_weights(input_shape)` it at the END of your initialize_weights in descendants.
        Args:
            input_shape (Union[int, Tuple[int, ...], List[int]]): Shape, that is nessesary to init weights.
        """
        self.initialized_ = True
        self.regularizer.define_params(self.parameters)
        return

    def get_parameters(self) -> List[Matrix]:
        """
        Method, that returns list of layer parameters.
        Returns:
            params (List[Matrix]): List of layer parameters.
        """
        return self.parameters

    def get_regularizer(self):
        """
        Method, that returns layer regularizer.
        Returns:
            reguls (BaseRegularizer): Layer regularizer.
        """
        return self.regularizer

    @abstractmethod
    def forward(self, **kwargs) -> Matrix:
        """
        Layer forward computation method.
        Raises:
            NotImplementedError: Method is not implemented.
        """
        raise NotImplementedError()

    def make_constant(self):
        """
        Method, that freezes all parameters.
        Returns:
            self (Layer): Return self layer.
        """
        for param in self.parameters:
            param.require_grad = False
        return self

    def __str__(self):
        return f"Base Layer."


class LinearLayer(Layer):
    """
    Linear layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        W (Matrix): **Parameter**. Linear parameters.
        bias (Matrix): **Parameter**. Bias parameters (if biased = True).
        n_neurons (int): Dimension of layer output. 
        activation (ActivationFunction): Activation function type in layer.
        biased (bool): Flag for bias usage. Default to True.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    W: Matrix
    bias: Matrix
    n_neurons: int
    activation: ActivationFunction
    biased: bool

    def __init__(self, n_neurons: int, activation: ActivationFunction, biased: bool = True, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        Linear layer class.
        Args:
            n_neurons (int): Dimension of layer output. 
            activation (ActivationFunction): Activation function type in layer.
            biased (bool, optional): Flag for bias usage. Default to True.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.n_neurons = n_neurons
        self.activation = activation
        self.regularizer = regularizer
        self.biased = biased
        self.W = None
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        k = np.sqrt(1 / np.prod(input_shape[:-1]))
        self.W = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.parameters = [self.W]
        if self.biased:
            self.bias = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons,), require_grad=True)
            self.parameters = [self.W, self.bias]
        self.parameters += self.activation.get_parameters()
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Linear layer forward operation \n
        - `y = activation(X @ W + bias)` if biased,
        - `y = activation(X @ W)` if not biased.
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Layer output.
        """
        if not self.initialized_:
            input_neurons = X.shape[-1]
            linear_shape = (input_neurons, self.n_neurons)
            self.initialize_weights(linear_shape)

        if self.biased:
            return self.activation(X @ self.W + self.bias, **kwargs)

        return self.activation(X @ self.W, **kwargs)

    def __str__(self):
        return f"Linear Layer with n_neurons {self.n_neurons}, " \
               f"biased {self.biased}, " \
               f"activation {self.activation}, " \
               f"regularizer {self.regularizer}."


class BatchNormLayer(Layer):
    """
    Batch normalization layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        gamma (Matrix): **Parameter**. Linear gamma normalization parameters.
        beta (Matrix): **Parameter**. Bias beta normalization parameters.
        running_mean (ndarray): Running latent mean estimation.
        running_var (ndarray): Running latent variance estimation.
        momentum (float): Running latent momentum for mean and variance estimators. Default to 0.9.
        channel_last (bool): Flag, if channel axis is last. Default to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    gamma: Matrix
    beta: Matrix
    running_mean: ndarray
    running_var: ndarray
    momentum: float
    channel_last: bool
 
    def __init__(self, momentum: float = 0.9, channel_last: bool = False):
        """
        Batch normalization layer class.
        Args:
            momentum (float, optional): Running latent momentum for mean and variance estimators. Defaults to 0.9.
            channel_last (bool, optional): Flag, if channel axis is last. Defaults to False.
        """
        super().__init__()
        self.momentum = momentum
        self.channel_last = channel_last
        self.gamma = None
        self.beta = None
        self.running_mean = None
        self.running_var = None
        return
 
    def initialize_weights(self, input_shape: Tuple[int]):
        self.gamma = Matrix.ones(input_shape, require_grad=True)
        self.beta = Matrix.zeros(input_shape, require_grad=True)
        self.running_mean = np.zeros(input_shape)
        self.running_var = np.ones(input_shape)
        self.parameters = [self.gamma, self.beta]
        super().initialize_weights(input_shape)
        return
 
    def forward(self, X: 'Matrix', train_mode: bool, **kwargs) -> Matrix:
        """
        Batch normalization layer forward operation \n
        - `y = gamma * (X - X[batch].mean) / (X[batch].var^2) + beta`
        Args:
            X (Matrix): Input Matrix
            train_mode (bool): Forward train mode flag.

        Returns:
            y (Matrix): Layer output.
        """
        norm_shape = (X.shape[1],) + (1,) * (X.ndim - 2)
        if self.channel_last:
            norm_shape = (X.shape[-1],)

        if not self.initialized_:
            self.initialize_weights(norm_shape)
 
        reduce_axes = (0,) + tuple(range(2, X.ndim))
        if self.channel_last:
            reduce_axes = tuple(range(0, X.ndim - 1))
 
        if train_mode:
            mean = Matrix.mean(X, axis=reduce_axes).reshape(norm_shape)
            X_centered = X - mean
            var = Matrix.mean(X_centered ** 2, axis=reduce_axes).reshape(norm_shape)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean.value
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var.value
        else:
            mean = Matrix(self.running_mean)
            X_centered = X - mean
            var = Matrix(self.running_var)
 
        X_normed = X_centered / (var + EPS) ** 0.5
        return X_normed * self.gamma + self.beta
 
    def __str__(self):
        return f"Batch Norm Layer with momentum {self.momentum} and channel last {self.channel_last}"
    

class LayerNormLayer(Layer):
    """
    Layer normalization layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        gamma (Matrix): **Parameter**. Linear gamma normalization parameters.
        beta (Matrix): **Parameter**. Bias beta normalization parameters.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    gamma: Matrix
    beta: Matrix

    def __init__(self):
        """
        Layer normalization layer class.
        """
        super().__init__()
        self.gamma = None
        self.beta = None

    def initialize_weights(self, input_shape: Tuple[int , ...]):
        n_features = input_shape[-1]
        self.gamma = Matrix.ones((n_features,), require_grad=True)
        self.beta = Matrix.zeros((n_features,), require_grad=True)
        self.parameters = [self.gamma, self.beta]
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Layer normalization layer forward operation \n
        - `y = gamma * (X - X[layer].mean) / (X[layer].var^2) + beta`
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        if not self.initialized_:
            self.initialize_weights(X.shape)

        mean = Matrix.mean(X, axis=-1, keepdims=True)
        var = Matrix.mean((X - mean) ** 2, axis=-1, keepdims=True)
        X_normed = (X - mean) / (var + EPS) ** 0.5
        return X_normed * self.gamma + self.beta

    def __str__(self):
        return f"Layer Norm Layer."


class DropOutLayer(Layer):
    """
    Droping out layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        prob (float): Probability of dropout. Default to 0.1.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    prob: float

    def __init__(self, prob: float = 0.1):
        """
        Droping out layer class. Don't have parameters.
        Args:
            prob (float, optional): Probability of dropout. Defaults to 0.1.
        
        Raises:
            ValueError: Dropout probability not in [0, 1).
        """
        super().__init__()
        if not 0 <= prob < 1:
            raise ValueError(f"Dropout probability must be in [0, 1), got {prob}")
        self.prob = prob
        self.initialized_ = True
        return

    def forward(self, X: Matrix, train_mode: bool, **kwargs) -> Matrix:
        """
        Dropout layer forward operation \n
        - `y = X * Drop_mask / (1 - prob)` if train_mode = True
        - `y = X` if train_mode = False
        Args:
            X (Matrix): Input Matrix
            train_mode (bool): Forward train mode flag.

        Returns:
            y (Matrix): Layer output.
        """
        if train_mode:
            d_shape = (1,) + X.shape[1:]
            d = np.random.uniform(low=0, high=1, size=d_shape)
            D = Matrix(d > self.prob) / (1 - self.prob)
            return D * X
        else:
            return X

    def __str__(self):
        return f"Dropout Layer with zero probability {self.prob}."


class EmbeddingLayer(Layer):
    """
    Embedding layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Emb (Matrix): **Parameter**. Embedding matrix parameters.
        emb_num (int): Number of embeddings.
        emb_dim (int): Dimension of embeddings.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    Emb: Matrix
    emb_num: int
    emb_dim: int

    def __init__(self, emb_num: int, emb_dim: int):
        """
        Embedding layer class.
        Args:
            emb_num (int): Number of embeddings.
            emb_dim (int): Dimension of embeddings.
        """
        super().__init__()
        self.emb_num = emb_num
        self.emb_dim = emb_dim
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.Emb = Matrix.uniform(low=-1, high=1, shape=input_shape, require_grad=True)
        self.parameters = [self.Emb]
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Embedding layer forward operation \n
        Take embedding by input indexes.
        Args:
            X (Matrix): Input Matrix.

        Raises:
            ValueError: Can't find embedding by index.

        Returns:
            y (Matrix): Layer output.
        """
        if not self.initialized_:
            self.initialize_weights((self.emb_num, self.emb_dim))
        
        indices = X.value.astype(int)
        if (np.max(indices) > self.emb_num - 1) or (np.min(indices) < -self.emb_num):
            raise ValueError(f"Can't find embedding by index. Maximum index of embedding {self.emb_num}")
        
        embeddings = Matrix.take(self.Emb, indices, axis=0)
        return embeddings

    def __str__(self):
        return f"Embedding Layer with number of embeddings {self.emb_num}, " \
               f"dimension {self.emb_dim}."
    

class CosSinPosEncoderLayer(Layer):
    """
    Cosine-Sinus positional encoding layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
       emb_dim (int): Positional encoding dimension.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    emb_dim: int

    def __init__(self, emb_dim: int):
        """
        Cosine-Sinus positional encoding layer class.
        Args:
            emb_dim (int): Positional encoding dimension.
        """
        super().__init__()
        self.emb_dim = emb_dim
        self.initialized_ = True
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Positional encoding forward operation \n
        - `pos_code[i] = sin(i / (10000 ^ dim)`, `dim % 2 == 0`
        - `pos_code[i] = cos(i / (10000 ^ dim)`, `dim % 2 == 1` \n
        then add it to input: \n
        ` y = X + pos_codes`
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        seq_len = X.shape[1]
        emb_dim = self.emb_dim

        poses = np.arange(seq_len).reshape(-1, 1)
        dims = np.arange(0, emb_dim, 2) / emb_dim

        pos_codes = Matrix.zeros((seq_len, emb_dim), require_grad=False)
        pos_codes[:, 0::2] = Matrix.sin(poses / 10000 ** dims)
        pos_codes[:, 1::2] = Matrix.cos(poses / 10000 ** dims)
        pos_codes = pos_codes.reshape(shape=(1, *pos_codes.shape))
        return X + pos_codes
    
    def __str__(self):
        return f"CosSin Positional Encoder Layer with embedding dimension {self.emb_dim}."


class FlattenLayer(Layer):
    """
    Flattening layer class. Don't have parameters.
    """
    def __init__(self):
        """
        Flattening layer class.
        """
        super().__init__()
        self.initialized_ = True
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Flattening forward operation \n
        Just reshape input to (batches, prod(input_shape))
        Args:
            X (Matrix): Input Matrix.
        
        Returns:
            y (Matrix): Layer output.
        """
        batches = X.shape[0]
        n_features = math.prod(X.shape[1:])
        X_reshaped = X.reshape(shape=(batches, n_features))
        return X_reshaped

    def __str__(self):
        return f"Flatten layer."


class ReshapeLayer(Layer):
    """
    Reshaping layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
       output_shape (Tuple[int, ...]): Output shape after layer.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    output_shape: Tuple[int, ...]

    def __init__(self, output_shape: Tuple[int, ...]):
        """
        Reshaping layer class.
        Args:
            output_shape (Tuple[int, ...]): Output shape after layer.
        """
        super().__init__()                                              
        self.output_shape = output_shape                                                                                                                                                                                                                                                                                                  
        self.initialized_ = True
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Reshaping forward operation \n
        Just reshape input to (batches,) + output_shape
        Args:
            X (Matrix): Input Matrix.
        
        Returns:
            y (Matrix): Layer output.
        """
        batches = X.shape[0]
        X_reshaped = X.reshape(shape=(batches, *self.output_shape))
        return X_reshaped

    def __str__(self):
        return f"Reshape layer with output shape {self.output_shape}."