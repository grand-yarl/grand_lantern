from copy import deepcopy
from typing import Tuple
from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer
from grandlantern.layers import ActivationFunction, Tanh, Sigmoid
from grandlantern.layers import BaseRegularizer
from grandlantern.dataiterators import TOKEN_BOS


class RNNCell(Layer):
    """
    Recursive linear cell class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wx (Matrix): **Parameter**. Linear input parameters.
        Wh (Matrix): **Parameter**. Linear hidden parameters.
        bias (Matrix): **Parameter**. Bias parameters (if biased = True).
        n_neurons (int): Dimension of layer hidden state. 
        activation (ActivationFunction): Activation function type in layer.
        biased (bool): Flag for bias usage. Default to True.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    Wx: Matrix
    Wh: Matrix
    bias: Matrix
    n_neurons: int
    activation: ActivationFunction
    biased: bool

    def __init__(self, n_neurons: int, activation: ActivationFunction, biased: bool = True, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        Recursive linear cell class.
        Args:
            n_neurons (int): Dimension of layer hidden state.
            activation (ActivationFunction): Activation function type in layer.
            biased (bool, optional): Flag for bias usage. Defaults to True.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.n_neurons = n_neurons
        self.activation = activation
        self.regularizer = regularizer
        self.biased = biased
        self.Wx = None
        self.Wh = None
        return
    
    def initialize_weights(self, input_shape: Tuple[int, ...]):
        k = np.sqrt(1 / input_shape[0])
        self.Wx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)
        self.parameters = [self.Wx, self.Wh]

        if self.biased:
            self.bias = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons,), require_grad=True)
            self.parameters = [self.Wx, self.Wh, self.bias]
        super().initialize_weights(input_shape)
        return
    
    def forward(self, X: Matrix, H: Matrix, **kwargs) -> Matrix:
        """
        Recursize linear cell layer forward operation \n
        - `H_next = activation(X @ Wx + H @ Wh + bias)` if biased,
        - `H_next = activation(X @ Wx + H @ Wh)` if not biased.
        Args:
            X (Matrix): Input Matrix.
            H (Matrix): Previous hidden state Matrix.

        Returns:
            H_next (Matrix): Next hidden state.
        """
        if not self.initialized_:
            input_neurons = X.shape[-1]
            linear_shape = (input_neurons, self.n_neurons)
            self.initialize_weights(linear_shape)

        if (self.biased):
            H_next = self.activation(X @ self.Wx + H @ self.Wh + self.bias)
        else:
            H_next = self.activation(X @ self.Wx + H @ self.Wh)
        return H_next
    
    def __str__(self):
        return f"RNN linear cell with n_neurons {self.n_neurons}, " \
               f"biased {self.biased}, " \
               f"activation {self.activation}, " \
               f"regularizer {self.regularizer}."


class LSTMCell(Layer):
    """
    LSTM cell class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wfx (Matrix): **Parameter**. Forget gate input parameters.
        Wfh (Matrix): **Parameter**. Forget gate state parameters.
        Wix (Matrix): **Parameter**. Input gate input parameters.
        Wih (Matrix): **Parameter**. Input gate state parameters.
        Wcx (Matrix): **Parameter**. Cell gate input parameters.
        Wch (Matrix): **Parameter**. Cell gate state parameters.
        Wox (Matrix): **Parameter**. Output gate input parameters.
        Woh (Matrix): **Parameter**. Output gate state parameters.
        bias_f (Matrix): **Parameter**. Forget gate bias parameters (if biased = True).
        bias_i (Matrix): **Parameter**. Input gate bias parameters (if biased = True).
        bias_c (Matrix): **Parameter**. Cell gate bias parameters (if biased = True).
        bias_o (Matrix): **Parameter**. Output gate bias parameters (if biased = True).
        n_neurons (int): Dimension of layer state.
        biased (bool): Flag for bias usage. Default to True.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    # Forget gate
    Wfx: Matrix
    Wfh: Matrix
    bias_f: Matrix
    # Input gate
    Wix: Matrix
    Wih: Matrix
    bias_i: Matrix
    # Cell gate
    Wcx: Matrix
    Wch: Matrix
    bias_c: Matrix
    # Output gate
    Wox: Matrix
    Woh: Matrix
    bias_o: Matrix

    n_neurons: int
    biased: bool

    def __init__(self, n_neurons: int, biased: bool = True, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        LSTM cell class.
        Args:
            n_neurons (int): Dimension of layer state.
            biased (bool, optional): Flag for bias usage. Defaults to True.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.n_neurons = n_neurons
        self.regularizer = regularizer
        self.biased = biased

        self.Wfx = None
        self.Wfh = None
        self.Wix = None
        self.Wih = None
        self.Wcx = None
        self.Wch = None
        self.Wox = None
        self.Woh = None
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        k = np.sqrt(1 / self.n_neurons)
        self.Wfx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wfh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)

        self.Wix = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wih = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)

        self.Wcx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wch = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)

        self.Wox = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Woh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)
        self.parameters = [self.Wfx, self.Wfh, self.Wix, self.Wih, self.Wcx, self.Wch, self.Wox, self.Woh]

        if self.biased:
            self.bias_f = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.bias_i = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.bias_c = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.bias_o = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.parameters = [self.Wfx, self.Wfh, self.Wix, self.Wih, self.Wcx, self.Wch, self.Wox, self.Woh,
                               self.bias_f, self.bias_i, self.bias_c, self.bias_o]
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, H: Matrix, C: Matrix, **kwargs):
        """
        LSTM cell layer forward operation \n
        - If biased:
        ```
            f = sigmoid(X @ Wfx + H @ Wfh + bias_f) # Forget gate
            i = sigmoid(X @ Wix + H @ Wih + bias_i) # Input gate
            c = tanh(X @ Wcx + H @ Wch + bias_c)    # Cell gate
            o = sigmoid(X @ Wox + H @ Woh + bias_o) # Output gate
            C_next = (f_t * C + i_t * c_t)
            H_next = o_t * tanh(C_next)
        ``` 
        - If not biased:
        ```
            f = sigmoid(X @ Wfx + H @ Wfh) # Forget gate
            i = sigmoid(X @ Wix + H @ Wih) # Input gate
            c = tanh(X @ Wcx + H @ Wch)    # Cell gate
            o = sigmoid(X @ Wox + H @ Woh) # Output gate
            C_next = (f_t * C + i_t * c_t)
            H_next = o_t * tanh(C_next)
        ```
        Args:
            X (Matrix): Input Matrix.
            H (Matrix): Previous hidden state Matrix.
            C (Matrix): Previous cell state Matrix.

        Returns:
            H_next (Matrix): Next hidden state.
            C_next (Matrix): Next cell state.
        """
        if not self.initialized_:
            input_neurons = X.shape[-1]
            input_shape = (input_neurons, self.n_neurons)
            self.initialize_weights(input_shape)

        if self.biased:
            f_t = Matrix.sigmoid(X @ self.Wfx + H @ self.Wfh + self.bias_f)
            i_t = Matrix.sigmoid(X @ self.Wix + H @ self.Wih + self.bias_i)
            c_t = Matrix.tanh(X @ self.Wcx + H @ self.Wch + self.bias_c)
            C_next = (f_t * C + i_t * c_t)

            o_t = Matrix.sigmoid(X @ self.Wox + H @ self.Woh + self.bias_o)
            H_next = o_t * Matrix.tanh(C_next)
        else:
            f_t = Matrix.sigmoid(X @ self.Wfx + H @ self.Wfh)
            i_t = Matrix.sigmoid(X @ self.Wix + H @ self.Wih)
            c_t = Matrix.tanh(X @ self.Wcx + H @ self.Wch)
            C_next = (f_t * C + i_t * c_t)

            o_t = Matrix.sigmoid(X @ self.Wox + H @ self.Woh)
            H_next = o_t * Matrix.tanh(C_next)
        return H_next, C_next

    def __str__(self):
        return f"LSTM cell with n_neurons {self.n_neurons}, " \
               f"biased {self.biased}, " \
               f"regularizer {self.regularizer}."


class GRUCell(Layer):
    """
    GRU cell class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wzx (Matrix): **Parameter**. Update gate input parameters.
        Wzh (Matrix): **Parameter**. Update gate state parameters.
        Wrx (Matrix): **Parameter**. Reset gate input parameters.
        Wrh (Matrix): **Parameter**. Reset gate state parameters.
        Whx (Matrix): **Parameter**. Hidden gate input parameters.
        Whh (Matrix): **Parameter**. Hidden gate state parameters.
        bias_z (Matrix): **Parameter**. Update gate bias parameters (if biased = True).
        bias_r (Matrix): **Parameter**. Reset gate bias parameters (if biased = True).
        bias_h (Matrix): **Parameter**. Hidden gate bias parameters (if biased = True).
        n_neurons (int): Dimension of layer state.
        biased (bool): Flag for bias usage. Default to True.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    # Update gate
    Wzx: Matrix
    Wzh: Matrix
    bias_z: Matrix
    # Reset gate
    Wrx: Matrix
    Wrh: Matrix
    bias_r: Matrix
    # Hidden gate
    Whx: Matrix
    Whh: Matrix
    bias_h: Matrix

    n_neurons: int
    biased: bool

    def __init__(self, n_neurons: int, biased: bool = True, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        GRU cell class.
        Args:
            n_neurons (int): Dimension of layer state.
            biased (bool, optional): Flag for bias usage. Defaults to True.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.n_neurons = n_neurons
        self.regularizer = regularizer
        self.biased = biased

        self.Wzx = None
        self.Wzh = None
        self.Wrx = None
        self.Wrh = None
        self.Whx = None
        self.Whh = None
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        k = np.sqrt(1 / self.n_neurons)
        self.Wzx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wzh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)

        self.Wrx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Wrh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)

        self.Whx = Matrix.uniform(low=-k, high=k, shape=input_shape, require_grad=True)
        self.Whh = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons, self.n_neurons), require_grad=True)
        self.parameters = [self.Wzx, self.Wzh, self.Wrx, self.Wrh, self.Whx, self.Whh]

        if self.biased:
            self.bias_z = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.bias_r = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.bias_h = Matrix.uniform(low=-k, high=k, shape=(self.n_neurons), require_grad=True)
            self.parameters = [self.Wzx, self.Wzh, self.Wrx, self.Wrh, self.Whx, self.Whh,
                               self.bias_z, self.bias_r, self.bias_h]
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, H: Matrix, **kwargs):
        """
        GRU cell layer forward operation \n
        - If biased:
        ```
            z = sigmoid(X @ Wzx + H @ Wzh + bias_z)    # Update gate
            r = sigmoid(X @ Wrx + H @ Wrh + bias_r)    # Reset gate
            h = tanh((H * r) @ Whh + X @ Whx + bias_h) # Hidden gate
            H_next = (1 - z) * H + z * h
        ``` 
        - If not biased:
        ```
            z = sigmoid(X @ Wzx + H @ Wzh)      # Update gate
            r = sigmoid(X @ Wrx + H @ Wrh)      # Reset gate
            h = tanh((H * r) @ Whh + X @ Whx)   # Hidden gate
            H_next = (1 - z) * H + z * h
        ```
        Args:
            X (Matrix): Input Matrix.
            H (Matrix): Previous hidden state Matrix.

        Returns:
            H_next (Matrix): Next hidden state.
        """
        if not self.initialized_:
            input_neurons = X.shape[-1]
            input_shape = (input_neurons, self.n_neurons)
            self.initialize_weights(input_shape)

        if self.biased:
            z_t = Matrix.sigmoid(X @ self.Wzx + H @ self.Wzh + self.bias_z)
            r_t = Matrix.sigmoid(X @ self.Wrx + H @ self.Wrh + self.bias_r)
            h_t = Matrix.tanh((H * r_t) @ self.Whh + X @ self.Whx + self.bias_h)
            H_next = (1 - z_t) * H + z_t * h_t
        else:
            z_t = Matrix.sigmoid(X @ self.Wzx + H @ self.Wzh)
            r_t = Matrix.sigmoid(X @ self.Wrx + H @ self.Wrh)
            h_t = Matrix.tanh((H * r_t) @ self.Whh + X @ self.Whx)
            H_next = (1 - z_t) * H + z_t * h_t
        return H_next

    def __str__(self):
        return f"GRU cell with n_neurons {self.n_neurons}, " \
               f"biased {self.biased}, " \
               f"regularizer {self.regularizer}."


class RecursiveLayer(Layer):
    """
    Recursive layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        cell_layer (Layer): Cell layer to update hidden state
        h0 (Matrix): Hidden state initial value
        n_neurons (int): Dimension of layer hidden state.
        return_last (bool): Flag, that defines return last state (True) or all states (False). Defaults to False.
        train_init (bool): Flag, that defines initial state value h0 to be **parameter**. Defaults to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    cell_layer: Layer
    h0: Matrix
    n_neurons: int
    return_last: bool
    train_init: bool

    def __init__(self, cell_layer: Layer, return_last: bool = False, train_init: bool = False):
        """
        Recursive layer class.
        Args:
            cell_layer (Layer): Cell layer to update hidden state
            return_last (bool, optional): Flag, that defines return last state (True) or all states (False). Defaults to False.
            train_init (bool, optional): Flag, that defines initial state value h0 to be **parameter**. Defaults to False.
        """
        super().__init__()
        self.cell_layer = cell_layer
        self.train_init = train_init
        self.return_last = return_last 
        self.h0 = None
        self.n_neurons = self.cell_layer.n_neurons
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters = list(self.cell_layer.get_parameters())
        if self.train_init:
            self.parameters += [self.h0]
        super().initialize_weights(input_shape)
        return

    def forward(self, X: Matrix, H: Matrix = None, **kwargs):
        """
        Recursive layer forward operation \n
        Recursively compute hidden states:
        ```
        for t in range(time):
            H[t] = cell_layer(X[:, t-1], H[t-1])
        ```
        Args:
            X (Matrix): Input Matrix.
            H (Matrix): Initial value of hidden state.

        Returns:
            H (Matrix): Hidden state matrix 
        """
        batches = X.shape[0]
        if self.h0 is None:
            self.h0 = Matrix.zeros(shape=(self.n_neurons), require_grad=self.train_init)
        # Initialize latent state
        if H is None:
            h0_batch = Matrix.stack([self.h0] * X.shape[0], axis=0)
            h = [h0_batch]
        else:
            h = [H]
        # Initialize cell state for LSTM
        if isinstance(self.cell_layer, LSTMCell):
            c0 = Matrix.zeros(shape=(batches, self.n_neurons))
            c = [c0]

        for i in range(X.shape[1]):
            if isinstance(self.cell_layer, LSTMCell):
                h_i, c_i = self.cell_layer.forward(X[:, i], h[i], c[i], **kwargs)
                h.append(h_i)
                c.append(c_i)
            else:
                h_i = self.cell_layer.forward(X[:, i], h[i], **kwargs)
                h.append(h_i)

        if not self.initialized_:
            self.initialize_weights(X.shape)
        
        if self.return_last:
            return h[-1]
        
        H = Matrix.stack(h[1:], axis=1)
        return H

    def __str__(self):
        return f"Recursive Layer with train init {self.train_init}, return last {self.return_last}, cell {self.cell_layer}."


class BidirectionalRecursiveLayer(Layer):
    """
    Bidirectional recursive layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        train_init (bool): Flag, that defines initial state value h0 to be **parameter**. Defaults to False.
        right_recursive (RecursiveLayer): Recursive layer computing forward time.
        left_recursive (RecursiveLayer): Recursive layer computing backward time.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    train_init: bool
    right_recursive: RecursiveLayer
    left_recursive: RecursiveLayer

    def __init__(self, cell_layer: Layer, train_init: bool = False):
        """
        Bidirectional recursive layer class.
        Args:
            cell_layer (Layer): Cell layer to update hidden state
            train_init (bool, optional): Flag, that defines initial state value h0 to be **parameter**. Defaults to False.
        """
        super().__init__()
        self.train_init = train_init
        self.right_recursive = RecursiveLayer(cell_layer=deepcopy(cell_layer), return_last=False, train_init=train_init)
        self.left_recursive = RecursiveLayer(cell_layer=deepcopy(cell_layer), return_last=False, train_init=train_init)
        return

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters = self.right_recursive.get_parameters() + self.left_recursive.get_parameters()
        super().initialize_weights(input_shape)
        return
    
    def forward(self, X: Matrix, **kwargs):
        """
        Bidirectional recursive layer forward operation \n
        Compute hidden states from forward and backward and concat them:
        ```
            states_right = right_recursive(X)
            states_left = left_recursive(X_reversed)
            H = concat[states_right, states_left_reversed]
        ```
        Args:
            X (Matrix): Input Matrix.

        Returns:
            H (Matrix): Hidden state matrix 
        """
        states_right = self.right_recursive.forward(X, **kwargs)

        X_reversed = X[:, ::-1, :]
        states_left_reverced = self.left_recursive.forward(X_reversed, **kwargs)
        states_left = states_left_reverced[:, ::-1, :]

        if not self.initialized_:
            self.initialize_weights(X.shape)

        return Matrix.concat([states_right, states_left], axis=-1)
    
    def __str__(self):
        return f"Bidirectional Recursive Layer with train_init {self.train_init}, cell {self.right_recursive.cell_layer}."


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
        return Z

    def __str__(self):
        return f"SequenceToSequence Layer with encoder layer:\n\t{self.encoder},\n" \
               f"                              decoder layer:\n\t{self.decoder},\n" \
               f" begin of sequence token: {self.bos_token}."