from copy import deepcopy
from typing import Tuple, List, Union
from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer
from grandlantern.layers import ActivationFunction, Linear
from grandlantern.dataiterators import TOKEN_BOS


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

    def regularize(self) -> float:
        term = 0
        for layer in self.layers:
            term += layer.regularize()
        return term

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
        self.parameters += self.activation.get_parameters()
        super().initialize_weights(input_shape)
        return

    def regularize(self) -> float:
        term = self.skip_layer.regularize()
        if self.identity_layer:
            term = self.skip_layer.regularize() + self.identity_layer.regularize()
        return term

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
        return self.activation(identity + skip, **kwargs)

    def __str__(self):
        layer_str = f"Skip Connection Layer with skip sublayer : \n\t {self.skip_layer} \n" \
                    f"                       identity sublayer : \n\t {self.identity_layer} \n" \
                    f"                              activation : {self.activation}."
        return layer_str


class SeqToSeqLayer(Layer):
    """
    Sequence to sequence layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        encoder (Layer): Encoder Layer for input sequence.
        decoder (Layer): Decoder Layer for output sequence.
        bos_token (int): Begin of sequence token. Defaults to TOKEN_BOS.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    encoder: Layer
    decoder: Layer
    bos_token: int

    def __init__(self, encoder: Layer, decoder: Layer, bos_token: int = TOKEN_BOS):
        """ 
        Sequence to sequence layer class.
        Args:
            encoder (Layer): Encoder Layer for input sequence.
            decoder (Layer): Decoder Layer for output sequence.
            bos_token (int): Begin of sequence token. Defaults to TOKEN_BOS.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.bos_token = bos_token

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters = self.encoder.get_parameters() + self.decoder.get_parameters()
        super().initialize_weights(input_shape)
        return

    def regularize(self) -> float:
        return self.encoder.regularize() + self.decoder.regularize()

    def _shift_target_(self, Y: Matrix, Y_mask: Matrix = None):
        """
        Shift target sequence and masks method. Add BOS token to beginning of sequences.
        Args:
            Y (Matrix): Target sequence.
            Y_mask (Matrix, optional): Target sequence mask matrix. Defaults to None.

        Returns:
            y_shift (Matrix): Shifted target sequence
            y_mask_shift (Matrix): Shifted target sequence mask
        """
        n_batches = Y.shape[0]
        begin = Matrix(np.full(shape=(n_batches, 1), fill_value=self.bos_token), require_grad=False)
        y_shift = Matrix.concat([begin, Y[:, :-1]], axis=1)

        if (Y_mask is not None):
            ones = Matrix.ones(shape=(n_batches, 1), require_grad=False)
            y_mask_shift = Matrix.concat([ones, Y_mask[:, :-1]], axis=1)
        else:
            y_mask_shift = Y_mask
        
        return y_shift, y_mask_shift

    def encode(self, X: Matrix, X_mask: Matrix = None, **kwargs):
        """
        Encode input sequence method
        Args:
            X (Matrix): Input sequence.
            X_mask (Matrix, optional): Mask of input sequence. Defaults to None.

        Returns:
            H (Matrix): Input context Matrix.
        """
        return self.encoder.forward(X, self_mask = X_mask, **kwargs)

    def decode(self, Y: Matrix, H: Matrix, X_mask: Matrix = None, Y_mask: Matrix = None, **kwargs):
        """
        Decode output sequence method
        Args:
            Y (Matrix): Output sequence.
            H (Matrix): Input context Matrix.
            X_mask (Matrix, optional): Mask of input sequence. Defaults to None.
            Y_mask (Matrix, optional): Mask of output sequence. Defaults to None.

        Returns:
            Z (Matrix): Generated output sequence
        """
        return self.decoder(X = Y, H = H, self_mask = Y_mask, cross_mask = X_mask, **kwargs)

    def forward(self, X: Matrix, Y: Matrix, X_mask: Matrix = None, Y_mask: Matrix = None, **kwargs):
        """
        Sequence to sequence layer forward operation \n
        ```
            H = self.encode(X, X_mask)
            Y_shift, Y_mask_shift = self._shift_target_(Y, Y_mask)
            Z = self.decode(Y_shift, H = H, X_mask, Y_mask_shift)
        ```
        Args:
            Y (Matrix): Output sequence.
            H (Matrix): Input context Matrix.
            X_mask (Matrix, optional): Mask of input sequence. Defaults to None.
            Y_mask (Matrix, optional): Mask of output sequence. Defaults to None.

        Returns:
            Z (Matrix): Generated output sequence
        """
        H = self.encode(X = X, X_mask = X_mask, **kwargs)
        Y_shift, Y_mask_shift = self._shift_target_(Y, Y_mask)
        Z = self.decode(Y = Y_shift, H = H, X_mask = X_mask, Y_mask = Y_mask_shift, **kwargs)

        if not self.initialized_:
            self.initialize_weights(X.shape)
        
        return Z

    def __str__(self):
        return f"SequenceToSequence Layer with encoder layer:\n\t{self.encoder},\n" \
               f"                              decoder layer:\n\t{self.decoder},\n" \
               f" begin of sequence token: {self.bos_token}."