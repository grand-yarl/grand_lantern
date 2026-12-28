from grandlantern.backend import np
from grandlantern.matrix.Matrix import Matrix
from grandlantern.layers import Layer


class ActivationFunction(Layer):
    """
    Base class for activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def __init__(self):
        """
        Layer class for neural network usage.
        """
        super().__init__()
        self.initialized_ = True
        return

    def __call__(self, X: Matrix, **kwargs) -> Matrix:
        """
        Calling method for activation function (use forward method).
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return self.forward(X, **kwargs)

    def __str__(self):
        return f"Base"


class Linear(ActivationFunction):
    """
    Class for linear activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Linear activation forward operation \n
        - `y = X`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return X

    def __str__(self):
        return f"Linear"


class Sigmoid(ActivationFunction):
    """
    Class for sigmoid activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Sigmoid activation forward operation \n
        - `y = sigmoid(X)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        sigmoid = Matrix.sigmoid(X)
        return sigmoid

    def __str__(self):
        return f"Sigmoid"


class Tanh(ActivationFunction):
    """
    Class for hyperbolic tangent activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Hyperbolic tangent activation forward operation \n
        - `y = tanh(X)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        tanh = Matrix.tanh(X)
        return tanh

    def __str__(self):
        return f"Tanh"


class ReLU(ActivationFunction):
    """
    Class for ReLU activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        ReLU activation forward operation \n
        - `y = relu(X)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return Matrix.relu(X)

    def __str__(self):
        return f"ReLU"


class LReLU(ActivationFunction):
    """
    Class for Leaky ReLU activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        alpha (float): Leaky ReLU coefficient. Defaults to 0.01.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    alpha: float

    def __init__(self, alpha: float = 0.01):
        """
        Class for Leaky ReLU activation function.
        Args:
            alpha (float): Leaky ReLU coefficient. Defaults to 0.01.
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Leaky ReLU activation forward operation \n
        - `y = lrelu(X, alpha)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return Matrix.lrelu(X, alpha=self.alpha)

    def __str__(self):
        return f"LReLU with coefficient {self.alpha}."


class PReLU(ActivationFunction):
    """
    Class for Parameter ReLU activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        p_alpha (float): **Parameter**. Parameter ReLU coefficient.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    p_alpha: Matrix

    def __init__(self):
        """
        Class for Parameter ReLU activation function.
        """
        super().__init__()
        self.p_alpha = Matrix.uniform(shape=(1), low=0, high=1., require_grad=True)
        self.parameters = [self.p_alpha]

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Parameter ReLU activation forward operation \n
        - `y = lrelu(X, p_alpha)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return Matrix.lrelu(X, alpha=self.p_alpha)

    def __str__(self):
        return f"PReLU with parameter {self.p_alpha}"


class SiLU(ActivationFunction):
    """
    Class for sigmoid linear unit (SiLU) activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        SiLU activation forward operation \n
        - `y = X * sigmoid(X)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return X * Matrix.sigmoid(X)

    def __str__(self):
        return f"SiLU"


class SoftMax(ActivationFunction):
    """
    Class for SoftMax activation function.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        SoftMax activation forward operation \n
        - `y = softmax(X)`
        Args:
            X (Matrix): Input Matrix

        Returns:
            y (Matrix): Activation output.
        """
        return Matrix.safe_softmax(X)

    def __str__(self):
        return f"SoftMax"
