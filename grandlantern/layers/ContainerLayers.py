from copy import deepcopy
from typing import Tuple, List, Union
from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer
from grandlantern.layers import ActivationFunction, Linear


class SequenceLayer(Layer):
    """
    Sequence layer container class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        layers (List[Layer]): List of sequent layers to compute
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    layers: List[Layer]

    def __init__(self, layers: List[Layer]):
        """
        Sequence layer container class.
        Args:
            layers (List[Layer]): List of sequent layers to compute.
        """
        super().__init__()
        self.layers = layers
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        id_param_set = set()
        for layer in self.layers:
            for layer_param in layer.get_parameters():
                if id(layer_param) not in id_param_set:
                    id_param_set.add(id(layer_param))
                    self.parameters.append(layer_param)
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Union[Matrix, Tuple[Matrix]], **kwargs) -> Matrix:
        """
        Sequence layer forward operation \n
        Just go throught all layer sequently
        Args:
            X (Union[Matrix, Tuple[Matrix]]): Input Matrix.
            **kwargs (Dict): Dictionary of other arguments.
        
        Returns:
            y (Matrix): Layer output.
        """
        current = X
        for layer in self.layers:
            current = layer.forward(current, **kwargs)

        if not self.initialized_:
            self.initialize_weights(X.shape)
        return current

    def __str__(self):
        layer_str = f"Sequence Layer with sublayers : \n"
        for layer in self.layers:
            layer_str += f"\t - {str(layer)} \n"
        return layer_str
    

class SkipConnectionLayer(Layer):
    """
    Skip connection layer container class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        skip_layers (Layer): Layer around which make skip connections.
        identity_layer (Layer): Layer to make identity compatible size. Defaults to None.
        activation (ActivationFunction): Activation function type in layer. Defaults to Linear.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    skip_layer: Layer
    identity_layer: Layer
    activation: ActivationFunction

    def __init__(self, skip_layer: Layer, identity_layer: Layer = None, activation: ActivationFunction = None):
        """
        Skip connection layer container class.
        Args:
            skip_layer (Layer): Layer around which make skip connections.
            identity_layer (Layer, optional): Layer to make identity compatible size. Defaults to None.
            activation (ActivationFunction, optional): Activation function type in layer. Defaults to Linear.
        """
        super().__init__()
        self.skip_layer = skip_layer
        self.identity_layer = identity_layer
        self.activation = activation
        if not self.activation:
            self.activation = Linear()
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters += self.skip_layer.get_parameters()
        if self.identity_layer:
            self.parameters += self.identity_layer.get_parameters()
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, **kwargs) -> Matrix:
        """
        Skip connection layer forward operation \n
        - `y = activation(X + skip_layer(X))` if identity_layer is None,
        - `y = activation(identity_layer(X) + skip_layer(X))` if identity_layer is not None.
        Args:
            X (Matrix): Input Matrix.
            **kwargs (Dict): Dictionary of other arguments.

        Raises:
            ValueError: Uncompatible shapes: identity.shape != skip.shape.
        
        Returns:
            y (Matrix): Layer output.
        """
        skip = self.skip_layer.forward(X, **kwargs)
        identity = X
        if self.identity_layer:
            identity = self.identity_layer.forward(X, **kwargs)

        if not self.initialized_:
            self.initialize_weights(X.shape)
        
        if identity.shape != skip.shape:
            raise ValueError(f"Uncompatible shapes: identity {identity.shape} != skip {skip.shape}. Add or change identity layer.")
        return self.activation(identity + skip)

    def __str__(self):
        layer_str = f"Skip Connection Layer with skip sublayer : \n\t {self.skip_layer} \n" \
                    f"                       identity sublayer : \n\t {self.identity_layer} \n" \
                    f"                              activation : {self.activation}."
        return layer_str