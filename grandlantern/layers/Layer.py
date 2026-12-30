from typing import Tuple, List, Union
from abc import ABC, abstractmethod
from grandlantern.matrix.Matrix import Matrix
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
        return

    def get_parameters(self) -> List[Matrix]:
        """
        Method, that returns list of layer parameters.
        Returns:
            params (List[Matrix]): List of layer parameters.
        """
        return self.parameters

    def regularize(self) -> float:
        """
        Method, that returns regularizing term.
        Returns:
            term (float): Regularization term.
        """
        return self.regularizer(self.parameters)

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