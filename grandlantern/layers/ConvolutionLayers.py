from typing import Tuple, List, Union, Callable
from grandlantern.matrix.Matrix import Matrix
from grandlantern.layers import Layer, LinearLayer
from grandlantern.layers import ActivationFunction, BaseRegularizer


class ConvLayer(LinearLayer):
    """
    Convolution layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        W (Matrix): **Parameter**. Kernel parameters.
        bias (Matrix): **Parameter**. Bias parameters (if biased = True).
        kernel_size (Union[int, Tuple[int, ...], List[int]]): Kernel size of convolution.
        n_neurons (int): Dimension of channel output.
        activation (ActivationFunction): Activation function type in layer.
        stride (Union[int, Tuple[int, ...], List[int]]): Number of steps between windows. Defaults to None.
        dilation (Union[int, Tuple[int, ...], List[int]]): Number of steps between objects inside window. Defaults to None.
        biased (bool): Flag for bias usage. Default to True.
        channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    kernel_size: Union[int, Tuple[int, ...], List[int]]
    stride: Union[int, Tuple[int, ...], List[int]]
    dilation: Union[int, Tuple[int, ...], List[int]]
    channel_last: bool
 
    def __init__(self, 
                 kernel_size: Union[int, Tuple[int, ...], List[int]], 
                 channels_out: int, 
                 activation: ActivationFunction, 
                 stride: Union[int, Tuple[int, ...], List[int]] = None, 
                 dilation: Union[int, Tuple[int, ...], List[int]] = None, 
                 biased: bool = True, 
                 regularizer: BaseRegularizer = BaseRegularizer(), 
                 channel_last: bool = False):
        """
        Convolution layer class.
        Args:
            kernel_size (Union[int, Tuple[int, ...], List[int]]): Kernel size of convolution.
            channels_out (int): Dimension of channel output.
            activation (ActivationFunction): Activation function type in layer.
            stride (Union[int, Tuple[int, ...], List[int]]): Number of steps between windows. Defaults to None.
            dilation (Union[int, Tuple[int, ...], List[int]]): Number of steps between objects inside window. Defaults to None.
            biased (bool): Flag for bias usage. Default to True.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
            channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
        """
        super().__init__(channels_out, activation, biased, regularizer)
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.stride = stride
        self.channel_last = channel_last
        return
 
    def initialize_weights(self, input_shape: Tuple[int, ...]):
        super().initialize_weights(input_shape)
        return
 
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Convolution layer forward operation \n
        - `y = activation(conv(X, W) + bias)` if biased,
        - `y = activation(conv(X, W))` if not biased.
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        if not self.initialized_:
            channels_in = X.shape[1]
            if self.channel_last:
                channels_in = X.shape[-1]
            if isinstance(kernel_size, int):
                kernel_size = (kernel_size,) * (X.ndim - 2)
            kernel_shape = (channels_in,) + self.kernel_size + (self.n_neurons,)
            self.initialize_weights(kernel_shape)
 
        X_conv = Matrix.conv(obj=X, kernel=self.W, stride=self.stride, dilation=self.dilation, channel_last=self.channel_last)
    
        if self.biased:
            if self.channel_last:
                X_conv = X_conv + self.bias
            else:
                bias_shape = (1, self.n_neurons) + (1,) * (X_conv.ndim - 2)
                X_conv = X_conv + self.bias.reshape(bias_shape)
 
        return self.activation(X_conv, **kwargs)

    def __str__(self):
        return f"Convolutional Layer with kernel {self.kernel_size}, " \
               f"channels out {self.n_neurons}, " \
               f"activation {self.activation}, "  \
               f"stride {self.stride}, " \
               f"dilation {self.dilation}, " \
               f"biased {self.biased}, " \
               f"regularizer {self.regularizer}, " \
               f"channel last {self.channel_last}."

 
class PaddingLayer(Layer):
    """
    Padding layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        pad_sizes (Union[int, Tuple[int, ...], List[int]]): Padding sizes along axes (broadcast to last axes)
        channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    pad_sizes: Union[int, Tuple[int, ...], List[int]]
    channel_last: bool
 
    def __init__(self, pad_sizes: Union[int, Tuple[int, ...], List[int]], channel_last=False):
        """
        Padding layer class. Don't have parameters.
        Args:
            pad_sizes (Union[int, Tuple[int, ...], List[int]]): Padding sizes along axes (broadcast to last axes)
            channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
        """
        super().__init__()
        self.pad_sizes = pad_sizes
        self.channel_last = channel_last
        self.initialized_ = True
        return
 
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Padding layer forward operation \n
        Add paddings to last axes.
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        return Matrix.padding(X, pad_sizes = self.pad_sizes, channel_last = self.channel_last)

    def __str__(self):
        return f"Convolutional Layer with paddings sizes {self.pad_sizes}, channel last {self.channel_last}."

 
class PoolingLayer(Layer):
    """
    Pooling layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        window_size (Union[int, Tuple[int, ...], List[int]]): Size of polling windows.
        strategy (Callable[..., Matrix]): Function for pooling operation. Defaults to Matrix.mean.
        stride (Union[int, Tuple[int, ...], List[int]]): Number of steps between windows. Defaults to None.
        dilation (Union[int, Tuple[int, ...], List[int]]): Number of steps between objects inside window. Defaults to None.
        channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    window_size: Union[int, Tuple[int, ...], List[int]]
    strategy: Callable[..., Matrix]
    stride: Union[int, Tuple[int, ...], List[int]]
    dilation: Union[int, Tuple[int, ...], List[int]]
    channel_last: bool
 
    def __init__(self, 
                 window_size: Union[int, Tuple[int, ...], List[int]], 
                 strategy: Callable[..., 'Matrix'] = None, 
                 stride: Union[int, Tuple[int, ...], List[int]] = None, 
                 dilation: Union[int, Tuple[int, ...], List[int]] = None, 
                 channel_last: bool = False):
        """
        Pooling layer class. Don't have parameters.
        Args:
            window_size (Union[int, Tuple[int, ...], List[int]]): Size of polling windows.
            strategy (Callable[..., Matrix]): Function for pooling operation. Defaults to Matrix.mean.
            stride (Union[int, Tuple[int, ...], List[int]]): Number of steps between windows. Defaults to None.
            dilation (Union[int, Tuple[int, ...], List[int]]): Number of steps between objects inside window. Defaults to None.
            channel_last (bool): Flag if channels axis of Matrix is last. Defaults to False.
        """
        super().__init__()
        self.window_size = window_size
        self.strategy = strategy
        self.dilation = dilation
        self.stride = stride
        self.channel_last = channel_last
        self.initialized_ = True
        return
 
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Pooling layer forward operation \n
        Pool elements from windows by strategy.
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        return Matrix.pooling(obj=X, window_size=self.window_size, strategy=self.strategy, stride=self.stride, dilation=self.dilation, channel_last=self.channel_last)

    def __str__(self):
        return f"Pooling Layer with window {self.window_size}, " \
               f"strategy function {self.strategy}, " \
               f"stride {self.stride}, " \
               f"dilation {self.dilation}, " \
               f"channel last {self.channel_last}."

 
class UpsampleLayer(Layer):
    """
    Upsample layer class. Don't have parameters.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        repeats (Union[int, Tuple[int, ...], List[int]]): Number of repeats along axes (broadcast to last axes)
        axes (Union[int, Tuple[int, ...], List[int]], optional): Axes to repeat. Defaults to -1.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    repeats: Union[int, Tuple[int, ...], List[int]]
    axes: Union[int, Tuple[int, ...], List[int]]
 
    def __init__(self, repeats: Union[int, Tuple[int, ...], List[int]], axes: Union[int, Tuple[int, ...], List[int]] = -1):
        """
        Upsample layer class. Don't have parameters.
        Args:
            repeats (Union[int, Tuple[int, ...], List[int]]): Number of repeats along axes (broadcast to last axes)
            axes (Union[int, Tuple[int, ...], List[int]], optional): Axes to repeat. Defaults to -1.
        """
        super().__init__()
        self.repeats = repeats
        self.axes = axes
        self.initialized_ = True
        return
 
    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Upsample layer forward operation \n
        Upsample channels by repeats times.
        Args:
            X (Matrix): Input Matrix.

        Returns:
            y (Matrix): Layer output.
        """
        return Matrix.upsample(X, repeats = self.repeats, axes = self.axes)

    def __str__(self):
        return f"Upsample Layer with repeats {self.repeats} by axes {self.axes}."