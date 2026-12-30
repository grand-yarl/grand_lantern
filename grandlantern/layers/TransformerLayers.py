from copy import deepcopy
from typing import Tuple, Union
from numpy import ndarray
from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer, LayerNormLayer, DropOutLayer, SequenceLayer
from grandlantern.layers import BaseRegularizer

NEG = -10e9


class MultiHeadAttentionLayer(Layer):
    """
    Attention layer class with multiple heads.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wq (Matrix): **Parameter**. Query linear projection parameters.
        Wk (Matrix): **Parameter**. Key linear projection parameters.
        Wv (Matrix): **Parameter**. Value linear projection parameters.
        Wo (Matrix): **Parameter**. Output linear projection parameters.
        bias_q (Matrix): **Parameter**. Query bias projection parameters (if biased = True).
        bias_k (Matrix): **Parameter**. Key bias projection parameters (if biased = True).
        bias_v (Matrix): **Parameter**. Value bias projection parameters (if biased = True).
        bias_o (Matrix): **Parameter**. Output bias projection parameters (if biased = True).
        n_neurons (int): Dimension of attention hidden state.
        n_heads (int): Number of attention heads.
        n_out (int):   Dimension of layer output. Defaults to value dimension.
        biased (bool): Flag for bias usage. Defaults to True.
        use_cache (bool): Flag for KV-cache usage. Defaults to False.
        k_cache (Matrix): Key matrix cache. Defaults to None.
        v_cache (Matrix): Value matrix cache. Defaults to None.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    Wq: Matrix
    Wk: Matrix
    Wv: Matrix
    Wo: Matrix
    bias_q: Matrix
    bias_k: Matrix
    bias_v: Matrix
    bias_o: Matrix
    n_neurons: int
    n_heads: int
    n_out: int
    biased: bool
    use_cache: bool
    k_cache: Matrix
    v_cache: Matrix
 
    def __init__(self, n_neurons: int, n_heads: int, n_out: int = None, biased: bool = True, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        Attention layer class with multiple heads.
        Args:
            n_neurons (int): Dimension of attention hidden state.
            n_heads (int): Number of attention heads.
            n_out (int, optional): Dimension of layer output. Defaults to value dimension.
            biased (bool, optional): Flag for bias usage. Defaults to True.
            use_cache (bool, optional): Flag for KV-cache usage. Defaults to False.
            regularizer (BaseRegularizer, optional): Layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.n_neurons = n_neurons
        self.n_heads = n_heads
        self.regularizer = regularizer
        self.n_out = n_out
        self.biased = biased
        self.use_cache = use_cache
        self.Wq = None
        self.Wk = None
        self.Wv = None
        self.Wo = None
        self.k_cache = None
        self.v_cache = None
    
    def initialize_weights(self, n_inputs_q: int, n_inputs_k: int, n_inputs_v: int):
        kq = np.sqrt(1 / n_inputs_q)
        kk = np.sqrt(1 / n_inputs_k)
        kv = np.sqrt(1 / n_inputs_v)
        ko = np.sqrt(1 / (self.n_heads * self.n_neurons))

        self.Wq = Matrix.uniform(low=-kq, high=kq, shape=(self.n_heads, n_inputs_q, self.n_neurons), require_grad=True)
        self.Wk = Matrix.uniform(low=-kk, high=kk, shape=(self.n_heads, n_inputs_k, self.n_neurons), require_grad=True)
        self.Wv = Matrix.uniform(low=-kv, high=kv, shape=(self.n_heads, n_inputs_v, self.n_neurons), require_grad=True)
        if self.n_out is None:
            self.n_out = n_inputs_v
        self.Wo = Matrix.uniform(low=-ko, high=ko, shape=(self.n_heads * self.n_neurons, self.n_out), require_grad=True)
        self.parameters = [self.Wq, self.Wk, self.Wv, self.Wo]
 
        if self.biased:
            self.bias_q = Matrix.uniform(low=-kq, high=kq, shape=(self.n_heads, 1, self.n_neurons), require_grad=True)
            self.bias_k = Matrix.uniform(low=-kk, high=kk, shape=(self.n_heads, 1, self.n_neurons), require_grad=True)
            self.bias_v = Matrix.uniform(low=-kv, high=kv, shape=(self.n_heads, 1, self.n_neurons), require_grad=True)
            self.bias_o = Matrix.uniform(low=-ko, high=ko, shape=(self.n_out), require_grad=True)
            self.parameters += [self.bias_q, self.bias_k, self.bias_v, self.bias_o]
        return

    def regularize(self) -> float:
        return self.regularizer([self.Wq, self.Wk, self.Wv, self.Wo])

    def _update_cache_(self, Xk: Matrix, Xv: Matrix, reset_cache: bool):
        """
        Update KV-cache method if cache is used.
        Args:
            Xk (Matrix): Key input Matrix.
            Xv (Matrix): Value input Matrix.
            reset_cache (bool): Flag to reset cache.

        Returns:
            K (Matrix): New key matrix.
            V (Matrix): New value matrix.
        """
        batches = Xk.shape[0]
        time_k, time_v = Xk.shape[1], Xv.shape[1]
        n_inputs_k, n_inputs_v = Xk.shape[-1], Xv.shape[-1]

        # If reset_cache - clean cache
        if reset_cache:
            self.k_cache = None
            self.v_cache = None
        # If empty cache - fill it (for 1 first step selfattn and full step crossattn)
        if (self.k_cache is None) and (self.v_cache is None):
            K_new = Xk.reshape((batches, 1, time_k, n_inputs_k)) @ self.Wk.reshape((1, self.n_heads, n_inputs_k, self.n_neurons))   # [Batches, Heads, Time_K, N_Neurons]
            V_new = Xv.reshape((batches, 1, time_v, n_inputs_v)) @ self.Wv.reshape((1, self.n_heads, n_inputs_v, self.n_neurons))   # [Batches, Heads, Time_V, N_Neurons]
            self.k_cache = K_new.detach()
            self.v_cache = V_new.detach()
            
        # If not empty cache and KV are 1 time ahead - concat cache (selfattn)
        time_k_cache, time_v_cache = self.k_cache.shape[2], self.v_cache.shape[2]
        if (time_k == time_k_cache + 1) and (time_v == time_v_cache + 1):
            K_new = Xk[:, -1, :].reshape((batches, 1, 1, n_inputs_k)) @ self.Wk.reshape((1, self.n_heads, n_inputs_k, self.n_neurons))    # [Batches, Heads, 1, N_Neurons]
            V_new = Xv[:, -1, :].reshape((batches, 1, 1, n_inputs_v)) @ self.Wv.reshape((1, self.n_heads, n_inputs_v, self.n_neurons))    # [Batches, Heads, 1, N_Neurons]
            self.k_cache = Matrix.concat([self.k_cache, K_new.detach()], axis = 2)
            self.v_cache = Matrix.concat([self.v_cache, V_new.detach()], axis = 2)
        return self.k_cache, self.v_cache
 
    def _reshape_mask_(self, mask: Matrix, batches: int, heads: int, time_q: int, time_k: int):
        """
        Method to reshape mask for attention.
        Args:
            mask (Matrix): Mask to reshape.
            batches (int): Number of batches.
            heads (int): Number of attention heads.
            time_q (int): Length of query sequence.
            time_k (int): Length of key sequence.

        Raises:
            ValueError: Unsupported 2D mask shape.
            ValueError: Unsupported 3D mask shape.
            ValueError: Unsupported 4D mask shape.
            ValueError: Unsupported mask ndim > 4.

        Returns:
            mask (Matrix): Reshaped mask
        """
        mask_val = mask
        if isinstance(mask, Matrix):
            mask_val = mask.value
 
        if mask_val.ndim == 1:                                              # [Time_K,] → [1, 1, 1, Time_K]
            mask_val = mask_val.reshape((1, 1, 1, time_k))
        elif mask_val.ndim == 2:
            if mask_val.shape == (batches, time_k):                         # [Batches, Time_K] → [Batches, 1, 1, Time_K]
                mask_val = mask_val.reshape((batches, 1, 1, time_k))
            elif mask_val.shape == (time_q, time_k):                        # [Time_Q, Time_K] → [1, 1, Time_Q, Time_K]
                mask_val = mask_val.reshape((1, 1, time_q, time_k))
            else:
                raise ValueError(f"Unsupported 2D mask: {mask_val.shape}")
        elif mask_val.ndim == 3:
            if mask_val.shape == (batches, heads, time_k):                  # [Batches, Heads, Time_K] → [Batches, Heads, 1, Time_K]
                mask_val = mask_val.reshape((batches, heads, 1, time_k))
            elif mask_val.shape == (heads, time_q, time_k):                 # [Heads, Time_Q, Time_K] → [1, Heads, Time_Q, Time_K]
                mask_val = mask_val.reshape((1, heads, time_q, time_k))
            elif mask_val.shape == (batches, time_q, time_k):               # [Batches, Time_Q, Time_K] → [Batches, 1, Time_Q, Time_K]
                mask_val = mask_val.reshape((batches, 1, time_q, time_k))
            else:
                raise ValueError(f"Unsupported 3D mask: {mask_val.shape}")
        elif mask_val.ndim == 4 and mask_val.shape != (batches, heads, time_q, time_k):
            raise ValueError(f"Unsupported 4D mask: {mask_val.shape}")
        elif mask_val.ndim != 4:
            raise ValueError(f"Unsupported mask ndim: {mask_val.ndim}")
        mask = Matrix(mask_val)
        return mask
    
    def forward(self, Xq: Matrix, Xk: Matrix, Xv: Matrix, train_mode: bool, mask: Union[Matrix, ndarray] = None, reset_cache: bool = False, **kwargs):
        """
        Multihead Attention forward operation \n
        If biased:
        ```
            for heads:
                Q_head = Xq @ Wq + bias_q
                K_head = Xk @ Wk + bias_k
                V_head = Xv @ Wv + bias_v
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo + bias_o
        ```
        If not biased
        ```
            for heads:
                Q_head = Xq @ Wq
                K_head = Xk @ Wk
                V_head = Xv @ Wv
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo
        ```
        Args:
            Xq (Matrix): Query input Matrix.
            Xk (Matrix): Key input Matrix.
            Xv (Matrix): Value input Matrix.
            train_mode (bool): Forward train mode flag.
            mask (Union[Matrix, ndarray], optional): Attention mask matrix. Defaults to None.
            reset_cache (bool): Flag to reset cache.

        Returns:
            Z (Matrix): Layer output.
        """
        # Shapes
        batches = Xq.shape[0]
        time_q, time_k, time_v = Xq.shape[1], Xk.shape[1], Xv.shape[1]
        n_inputs_q, n_inputs_k, n_inputs_v = Xq.shape[-1], Xk.shape[-1], Xv.shape[-1]
        
        # Masks
        if mask is not None:
            mask = self._reshape_mask_(mask, batches, self.n_heads, time_q, time_k)          
        if self.Wq is None:
            self.initialize_weights(Xq.shape[-1], Xk.shape[-1], Xv.shape[-1])
 
        # Projections
        if (self.use_cache) and (not train_mode):
            time_q = 1
            Q = Xq[:, -1, :].reshape((batches, 1, time_q, n_inputs_q)) @ self.Wq.reshape((1, self.n_heads, n_inputs_q, self.n_neurons))     # [Batches, Heads, 1, N_Neurons]
            K, V = self._update_cache_(Xk, Xv, reset_cache)                                                                                 # [Batches, Heads, Time_K, N_Neurons]
        else:
            Q = Xq.reshape((batches, 1, time_q, n_inputs_q)) @ self.Wq.reshape((1, self.n_heads, n_inputs_q, self.n_neurons))               # [Batches, Heads, Time_Q, N_Neurons]
            K = Xk.reshape((batches, 1, time_k, n_inputs_k)) @ self.Wk.reshape((1, self.n_heads, n_inputs_k, self.n_neurons))               # [Batches, Heads, Time_K, N_Neurons]
            V = Xv.reshape((batches, 1, time_v, n_inputs_v)) @ self.Wv.reshape((1, self.n_heads, n_inputs_v, self.n_neurons))               # [Batches, Heads, Time_V, N_Neurons]
        if self.biased:
            Q = Q + self.bias_q
            K = K + self.bias_k
            V = V + self.bias_v
        
        # Attention
        logits = (Q @ K.transpose() / np.sqrt(self.n_neurons))                  #  [Batches, Heads, Time_Q, Time_K]
        if mask is not None:
            logits = logits + (1 - mask) * NEG
        probas = Matrix.safe_softmax(logits, axis = -1)                         #  [Batches, Heads, Time_Q, Time_K]
        Z = probas @ V                                                          #  [Batches, Heads, Time_Q, N_Neurons]
        
        # Aggregate heads
        Z = Z.transpose((0, 2, 1, 3))                                           #  [Batches, Time_Q, Heads, N_Neurons]
        Z_full = Z.reshape((batches, time_q, self.n_heads * self.n_neurons))    #  [Batches, Time_Q, Heads * N_Neurons]
        Z_out = Z_full @ self.Wo                                                #  [Batches, Time_Q, N_Out]
        if self.biased:
            Z_out = Z_out + self.bias_o
        return Z_out
    
    def __str__(self):
        return f"MultiHead Attention Layer with n_neurons {self.n_neurons}, " \
            f"n_heads {self.n_heads}, " \
            f"biased {self.biased}, " \
            f"use KV-cache {self.use_cache}, " \
            f"regularizer {self.regularizer}."


class SelfAttentionLayer(MultiHeadAttentionLayer):
    """
    Self Attention layer class with multiple heads.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wq (Matrix): **Parameter**. Query linear projection parameters.
        Wk (Matrix): **Parameter**. Key linear projection parameters.
        Wv (Matrix): **Parameter**. Value linear projection parameters.
        Wo (Matrix): **Parameter**. Output linear projection parameters.
        bias_q (Matrix): **Parameter**. Query bias projection parameters (if biased = True).
        bias_k (Matrix): **Parameter**. Key bias projection parameters (if biased = True).
        bias_v (Matrix): **Parameter**. Value bias projection parameters (if biased = True).
        bias_o (Matrix): **Parameter**. Output bias projection parameters (if biased = True).
        n_neurons (int): Dimension of attention hidden state.
        n_heads (int): Number of attention heads.
        n_out (int):   Dimension of layer output. Defaults to value dimension.
        biased (bool): Flag for bias usage. Defaults to True.
        use_cache (bool): Flag for KV-cache usage. Defaults to False.
        k_cache (Matrix): Key matrix cache. Defaults to None.
        v_cache (Matrix): Value matrix cache. Defaults to None.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def __init__(self, n_neurons: int, n_heads: int, n_out: int = None, biased: bool = True, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        super().__init__(n_neurons, n_heads, n_out, biased, use_cache, regularizer)

    def forward(self, Xqkv: Matrix, train_mode: bool, mask: Matrix = None, reset_cache: bool = False, **kwargs):
        """
        Self Attention forward operation \n
        If biased:
        ```
            for heads:
                Q_head = Xqkv @ Wq + bias_q
                K_head = Xqkv @ Wk + bias_k
                V_head = Xqkv @ Wv + bias_v
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo + bias_o
        ```
        If not biased
        ```
            for heads:
                Q_head = Xqkv @ Wq
                K_head = Xqkv @ Wk
                V_head = Xqkv @ Wv
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo
        ```
        Args:
            Xqkv (Matrix): Query, Key and Value input Matrix.
            train_mode (bool): Forward train mode flag.
            mask (Union[Matrix, ndarray], optional): Attention mask matrix. Defaults to None.
            reset_cache (bool): Flag to reset cache.

        Returns:
            Z (Matrix): Layer output.
        """
        return super().forward(Xqkv, Xqkv, Xqkv, train_mode, mask, reset_cache, **kwargs)

    def __str__(self):
        return f"Self Attention Layer with n_neurons {self.n_neurons}, " \
               f"n_heads {self.n_heads}, " \
               f"biased {self.biased}, " \
               f"use KV-cache {self.use_cache}, " \
               f"regularizer {self.regularizer}."


class CrossAttentionLayer(MultiHeadAttentionLayer):
    """
    Cross Attention layer class with multiple heads.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        Wq (Matrix): **Parameter**. Query linear projection parameters.
        Wk (Matrix): **Parameter**. Key linear projection parameters.
        Wv (Matrix): **Parameter**. Value linear projection parameters.
        Wo (Matrix): **Parameter**. Output linear projection parameters.
        bias_q (Matrix): **Parameter**. Query bias projection parameters (if biased = True).
        bias_k (Matrix): **Parameter**. Key bias projection parameters (if biased = True).
        bias_v (Matrix): **Parameter**. Value bias projection parameters (if biased = True).
        bias_o (Matrix): **Parameter**. Output bias projection parameters (if biased = True).
        n_neurons (int): Dimension of attention hidden state.
        n_heads (int): Number of attention heads.
        n_out (int):   Dimension of layer output. Defaults to value dimension.
        biased (bool): Flag for bias usage. Defaults to True.
        use_cache (bool): Flag for KV-cache usage. Defaults to False.
        k_cache (Matrix): Key matrix cache. Defaults to None.
        v_cache (Matrix): Value matrix cache. Defaults to None.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    def __init__(self, n_neurons: int, n_heads: int, n_out: int = None, biased: bool = True, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        super().__init__(n_neurons, n_heads, n_out, biased, use_cache, regularizer)

    def _update_cache_(self, Xk: Matrix, Xv: Matrix, reset_cache: bool):
            """
            Update KV-cache method if cache is used.
            Args:
                Xk (Matrix): Key input Matrix.
                Xv (Matrix): Value input Matrix.
                reset_cache (bool): Flag to reset cache.
    
            Returns:
                K (Matrix): New key matrix.
                V (Matrix): New value matrix.
            """
            batches = Xk.shape[0]
            time_k, time_v = Xk.shape[1], Xv.shape[1]
            n_inputs_k, n_inputs_v = Xk.shape[-1], Xv.shape[-1]
    
            # If reset_cache - fill it with new (full step crossattn)
            if (reset_cache) or (self.k_cache is None):
                K_new = Xk.reshape((batches, 1, time_k, n_inputs_k)) @ self.Wk.reshape((1, self.n_heads, n_inputs_k, self.n_neurons))   # [Batches, Heads, Time_K, N_Neurons]
                V_new = Xv.reshape((batches, 1, time_v, n_inputs_v)) @ self.Wv.reshape((1, self.n_heads, n_inputs_v, self.n_neurons))   # [Batches, Heads, Time_V, N_Neurons]
                self.k_cache = K_new.detach()
                self.v_cache = V_new.detach()
            return self.k_cache, self.v_cache

    def forward(self, Xq: Matrix, Xkv: Matrix, train_mode: bool, mask: Matrix = None, reset_cache: bool = False, **kwargs):
        """
        Cross Attention forward operation \n
        If biased:
        ```
            for heads:
                Q_head = Xq @ Wq + bias_q
                K_head = Xkv @ Wk + bias_k
                V_head = Xkv @ Wv + bias_v
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo + bias_o
        ```
        If not biased
        ```
            for heads:
                Q_head = Xq @ Wq
                K_head = Xkv @ Wk
                V_head = Xkv @ Wv
                probas_head = softmax((Q_head @ K_head.T / sqrt(n_neurons)) * mask)
                Z_head = probas @ V_head
            Z_full = concat[Z_head for head]
            Z = Z_full @ Wo
        ```
        Args:
            Xq (Matrix): Query input Matrix.
            Xkv (Matrix): Key and Value input Matrix.
            train_mode (bool): Forward train mode flag.
            mask (Union[Matrix, ndarray], optional): Attention mask matrix. Defaults to None.
            reset_cache (bool): Flag to reset cache.

        Returns:
            Z (Matrix): Layer output.
        """
        return super().forward(Xq, Xkv, Xkv, train_mode, mask, reset_cache, **kwargs)

    def __str__(self):
        return f"Cross Attention Layer with n_neurons {self.n_neurons}, " \
               f"n_heads {self.n_heads}, " \
               f"biased {self.biased}, " \
               f"use KV-cache {self.use_cache}, " \
               f"regularizer {self.regularizer}."


class SelfTransformerLayer(Layer):
    """
    Self Transformer Layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes: 
        pre_norm (bool): Flag for using normalization before layers. Defaults to False.
        use_causal (bool): Flag for using causal mask in self attention. Defaults to False.
        causal_mask (Matrix): Causal mask in self attention. Defaults to None.
        attention_layer (SelfAttentionLayer): Self attention layer in transformer.
        ffn_layer (Layer): Feed forward layer in transformer.
        norm1 (LayerNormLayer): First Layer Normalization in transformer.
        norm2 (LayerNormLayer): Second Layer Normalization in transformer.
        dropout1 (DropOutLayer): DropOut Layer after attention in transformer.
        dropout2 (DropOutLayer): DropOut Layer after feed forward in transformer.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    pre_norm: bool
    use_causal: bool
    causal_mask: Matrix
    # Layers
    attention_layer: SelfAttentionLayer
    ffn_layer: Layer
    norm1: LayerNormLayer
    norm2: LayerNormLayer
    dropout1: DropOutLayer
    dropout2: DropOutLayer

    def __init__(self, attn_neurons: int, n_heads: int, ffn_layer: Layer, dropout_prob: float = 0.1, pre_norm: bool = False, use_causal: bool = False, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        Self Transformer Layer class.
        Args:
            attn_neurons (int): Dimension of attention hidden state in one head.
            n_heads (int): Number of attention heads.
            ffn_layer (Layer): Feed forward layer in transformer.
            dropout_prob (float, optional): Probability of dropout. Defaults to 0.1.
            pre_norm (bool, optional): Flag for using normalization before layers. Defaults to False.
            use_causal (bool, optional): Flag for using causal mask in self attention. Defaults to False.
            use_cache (bool, optional): Flag for KV-cache usage. Defaults to False.
            regularizer (BaseRegularizer, optional): Attention layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.pre_norm = pre_norm
        self.use_causal = use_causal
        self.causal_mask = None
        # SubLayers
        self.attention_layer = SelfAttentionLayer(n_neurons=attn_neurons, n_heads=n_heads, use_cache=use_cache, regularizer=regularizer)
        self.ffn_layer = deepcopy(ffn_layer)
        self.norm1 = LayerNormLayer()
        self.norm2 = LayerNormLayer()
        self.dropout1 = DropOutLayer(prob=dropout_prob)
        self.dropout2 = DropOutLayer(prob=dropout_prob)
        return 

    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters = (self.attention_layer.get_parameters() + self.ffn_layer.get_parameters() +
                           self.norm1.get_parameters() + self.norm2.get_parameters())
        super().initialize_weights(input_shape)
        return

    def regularize(self) -> float:
        return self.attention_layer.regularize() + self.ffn_layer.regularize() + self.norm1.regularize() + self.norm2.regularize()

    def forward(self, X: Matrix, train_mode: bool, self_mask: Matrix = None, reset_cache: bool = False, **kwargs):
        """
        Self Transformer Layer forward operation \n
        If pre_norm:
        ```
            X_norm1 = norm1.forward(X)
            X_attn = attention_layer.forward(X_norm1)
            X_drop1 = dropout1.forward(X_attn)
            Y = X + X_drop1

            Y_norm2 = norm2.forward(Y)
            Y_ffn = ffn_layer.forward(Y_norm2)
            Y_drop2 = dropout2.forward(Y_ffn)
            Z = Y + Y_drop2
        ```
        If not pre_norm:
        ```
            X_attn = attention_layer.forward(X)
            X_drop1 = dropout1.forward(X_attn)
            X_add = X + X_drop1
            Y_norm1 = norm1.forward(X_add)
        
            Y_ffn = ffn_layer.forward(Y_norm1)
            Y_drop2 = dropout2.forward(Y_ffn)
            Y_add = Y_norm1 + Y_drop2
            Z = norm2.forward(Y_add)
        ```
        Args:
            X (Matrix): Input Matrix.
            train_mode (bool): Forward train mode flag.
            self_mask (Matrix, optional): Self attention mask matrix. Defaults to None.
            reset_cache (bool, optional): Flag to reset cache. Defaults to False.

        Returns:
            Z (Matrix): Layer output.
        """
        n_batches, seq_len = X.shape[0], X.shape[1]

        # Form causal mask
        if (self.use_causal) and (self.causal_mask is None):
            self.causal_mask = Matrix(np.stack(n_batches * [np.tril(np.ones((seq_len, seq_len)))], axis=0))

        # Form self mask
        if (self.attention_layer.k_cache is not None) and (not train_mode):         # Cache decode mode
            self_mask = self_mask
        elif self_mask is None:                                                     # Only causal mask
            self_mask = self.causal_mask
        else:                                                                       # Mix padding and causal mask
            if self_mask.shape == (n_batches, seq_len):
                self_mask = self_mask.reshape((n_batches, 1, seq_len))
            elif self_mask.shape == (seq_len,):
                self_mask = self_mask.reshape((1, 1, seq_len))
            if self.causal_mask is not None:
                self_mask = self.causal_mask * self_mask

        # Pre Norm
        if self.pre_norm:
            X_norm = self.norm1.forward(X, train_mode=train_mode)
        else:
            X_norm = X

        # Self Attention + DropOut
        X_attn = self.attention_layer.forward(X_norm, train_mode=train_mode, mask=self_mask, reset_cache=reset_cache)
        X_attn_drop = self.dropout1.forward(X_attn, train_mode=train_mode)
        Y = X + X_attn_drop

        # Pre Norm of Post Norm
        if self.pre_norm:
            Y_norm = self.norm2.forward(Y, train_mode=train_mode)
        else:
            Y_norm = self.norm1.forward(Y, train_mode=train_mode)
            Y = Y_norm

        # Feed Forward + DropOut
        Y_ffn = self.ffn_layer.forward(Y_norm, train_mode=train_mode)
        Y_ffn_drop = self.dropout2.forward(Y_ffn, train_mode=train_mode)
        Z = Y + Y_ffn_drop

        # Post Norm
        if not self.pre_norm:
            Z = self.norm2.forward(Z, train_mode=train_mode)
        	
        if not self.initialized_:
            self.initialize_weights(X.shape)
        return Z
    
    def __str__(self):
        return f"Self Transformer Layer with self attention layer: \n\t{self.attention_layer},\n" \
		       f"                              feed forward layer: \n\t {self.ffn_layer},\n" \
		       f"                                2 dropout layers: \n\t{self.dropout1},\n" \
               f"                     2 layer normalization layes: \n\t{self.norm1},\n" \
		       f"using causal mask {self.use_causal} and regularizer {self.regularizer}."


class CrossTransformerLayer(Layer):
    """
    Cross Transformer Layer class.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes: 
        pre_norm (bool): Flag for using normalization before layers. Defaults to False.
        use_causal (bool): Flag for using causal mask in self attention. Defaults to False.
        causal_mask (Matrix): Causal mask in self attention. Defaults to None.
        self_attention_layer (SelfAttentionLayer): Self attention layer in transformer.
        cross_attention_layer (CrossAttentionLayer): Cross attention layer in transformer.
        ffn_layer (Layer): Feed forward layer in transformer.
        norm1 (LayerNormLayer): First Layer Normalization in transformer.
        norm2 (LayerNormLayer): Second Layer Normalization in transformer.
        norm3 (LayerNormLayer): Third Layer Normalization in transformer.
        dropout1 (DropOutLayer): DropOut Layer after self attention in transformer.
        dropout2 (DropOutLayer): DropOut Layer after cross attention in transformer.
        dropout3 (DropOutLayer): DropOut Layer after feed forward in transformer.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """
    pre_norm: bool
    use_causal: bool
    causal_mask: Matrix
    # Layers
    self_attention_layer: SelfAttentionLayer
    cross_attention_layer: CrossAttentionLayer
    ffn_layer: Layer
    norm1: LayerNormLayer
    norm2: LayerNormLayer
    norm3: LayerNormLayer
    dropout1: DropOutLayer
    dropout2: DropOutLayer
    dropout3: DropOutLayer

    def __init__(self, attn_neurons: int, n_heads: int, ffn_layer: Layer, dropout_prob: float = 0.1, pre_norm: bool = False, use_causal: bool = False, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        """
        Cross Transformer Layer class.
        Args:
            attn_neurons (int): Dimension of attention hidden state in one head.
            n_heads (int): Number of attention heads.
            ffn_layer (Layer): Feed forward layer in transformer.
            dropout_prob (float, optional): Probability of dropout. Defaults to 0.1.
            pre_norm (bool, optional): Flag for using normalization before layers. Defaults to False.
            use_causal (bool, optional): Flag for using causal mask in self attention. Defaults to False.
            use_cache (bool, optional): Flag for KV-cache usage. Defaults to False.
            regularizer (BaseRegularizer, optional): Attention layer regularizer to give parameter penalty. Default to BaseRegularizer.
        """
        super().__init__()
        self.pre_norm = pre_norm
        self.use_causal = use_causal
        self.causal_mask = None
		# SubLayers
        self.self_attention_layer = SelfAttentionLayer(n_neurons=attn_neurons, n_heads=n_heads, use_cache=use_cache, regularizer=regularizer)
        self.cross_attention_layer = CrossAttentionLayer(n_neurons=attn_neurons, n_heads=n_heads, use_cache=use_cache, regularizer=regularizer)
        self.ffn_layer = deepcopy(ffn_layer)
        self.norm1 = LayerNormLayer()
        self.norm2 = LayerNormLayer()
        self.norm3 = LayerNormLayer()
        self.dropout1 = DropOutLayer(prob=dropout_prob)
        self.dropout2 = DropOutLayer(prob=dropout_prob)
        self.dropout3 = DropOutLayer(prob=dropout_prob)
	
    def initialize_weights(self, input_shape: Tuple[int, ...]):
        self.parameters = (self.norm1.get_parameters() + self.self_attention_layer.get_parameters() +
                           	   self.norm2.get_parameters() + self.cross_attention_layer.get_parameters() +
                           	   self.norm3.get_parameters() + self.ffn_layer.get_parameters())
        super().initialize_weights(input_shape)
        return

    def regularize(self) -> float:
        return (self.self_attention_layer.regularize() + self.cross_attention_layer.regularize() + self.ffn_layer.regularize() + 
                self.norm1.regularize() + self.norm2.regularize() + self.norm3.regularize())

    def forward(self, X: Matrix, H: Matrix, train_mode: bool, self_mask: Matrix = None, cross_mask: Matrix = None, reset_cache: bool = False, **kwargs):
        """
        Cross Transformer Layer forward operation \n
            If pre_norm:
            ```
                X_norm1 = norm1.forward(X)
                X_attn1 = self_attention_layer.forward(X_norm1)
                X_drop1 = dropout1.forward(X_attn1)
                Y1 = X + X_drop1

                X_norm2 = norm2.forward(Y1)
                X_attn2 = cross_attention_layer.forward(X_norm2, H)
                X_drop2 = dropout2.forward(X_attn2)
                Y2 = Y1 + X_drop2
    
                Y_norm3 = norm3.forward(Y2)
                Y_ffn = ffn_layer.forward(Y_norm3)
                Y_drop3 = dropout3.forward(Y_ffn)
                Z = Y2 + Y_drop3
            ```
            If not pre_norm:
            ```
                X_attn1 = self_attention_layer.forward(X)
                X_drop1 = dropout1.forward(X_attn1)
                X_add1 = X + X_drop1
                Y_norm1 = norm1.forward(X_add1)

                X_attn2 = cross_attention_layer.forward(Y_norm1, H)
                X_drop2 = dropout2.forward(X_attn2)
                X_add2 = X + X_drop2
                Y_norm2 = norm2.forward(X_add2)
            
                Y_ffn = ffn_layer.forward(Y_norm2)
                Y_drop3 = dropout3.forward(Y_ffn)
                Y_add = Y_norm1 + Y_drop3
                Z = norm3.forward(Y_add)
            ```
        Args:
            X (Matrix): Input Matrix.
            H (Matrix): Context Matrix.
            train_mode (bool): Forward train mode flag.
            self_mask (Matrix, optional): Self attention mask matrix. Defaults to None.
            cross_mask (Matrix, optional): Cross attention mask matrix. Defaults to None.
            reset_cache (bool, optional): Flag to reset cache. Defaults to False.

        Returns:
            Z (Matrix): Layer output.
        """
        n_batches, seq_len = X.shape[0], X.shape[1]
	
        # Form causal mask
        if (self.use_causal) and (self.causal_mask is None):
            self.causal_mask = Matrix(np.stack(n_batches * [np.tril(np.ones((seq_len, seq_len)))], axis=0))

        # Form self mask
        if (self.self_attention_layer.k_cache is not None) and (not train_mode):    # Cache decode mode
            self_mask = self_mask
        elif self_mask is None:                                                     # Only causal mask
            self_mask = self.causal_mask
        else:                                                                       # Mix padding and causal mask
            if self_mask.shape == (n_batches, seq_len):
                self_mask = self_mask.reshape((n_batches, 1, seq_len))
            elif self_mask.shape == (seq_len,):
                self_mask = self_mask.reshape((1, 1, seq_len))
            if self.causal_mask is not None:
                self_mask = self.causal_mask * self_mask

        # Pre Norm
        if self.pre_norm:
            X_norm1 = self.norm1.forward(X, train_mode=train_mode)
        else:
            X_norm1 = X

        # Self Attention + DropOut
        X_attn1 = self.self_attention_layer.forward(X_norm1, train_mode=train_mode, mask=self_mask, reset_cache=reset_cache)
        X_attn1_drop = self.dropout1.forward(X_attn1, train_mode=train_mode)
        Y1 = X + X_attn1_drop

        # Pre Norm of Post Norm
        if self.pre_norm:
            X_norm2 = self.norm2.forward(Y1, train_mode=train_mode)
        else:
            X_norm2 = self.norm1.forward(Y1, train_mode=train_mode)
            Y1 = X_norm2

        # Cross Attention + DropOut
        X_attn2 = self.cross_attention_layer.forward(X_norm2, H, train_mode=train_mode, mask=cross_mask, reset_cache=reset_cache)
        X_attn2_drop = self.dropout2.forward(X_attn2, train_mode=train_mode)
        Y2 = Y1 + X_attn2_drop

        # Pre Norm of Post Norm
        if self.pre_norm:
            X_norm3 = self.norm3.forward(Y2, train_mode=train_mode)
        else:
            X_norm3 = self.norm2.forward(Y2, train_mode=train_mode)
            Y2 = X_norm3

        # Feed Forward + DropOut
        Y_ffn = self.ffn_layer.forward(X_norm3, train_mode=train_mode)
        Y_ffn_drop = self.dropout3.forward(Y_ffn, train_mode=train_mode)
        Z = Y2 + Y_ffn_drop

        # Post Norm
        if not self.pre_norm:
            Z = self.norm3.forward(Z, train_mode=train_mode)
		
        if not self.initialized_:
            self.initialize_weights(X.shape)
        return Z
    
    def __str__(self):
        return f"Cross Transformer Layer with self attention layer: \n\t{self.self_attention_layer},\n" \
               f"                            cross attention layer: \n\t{self.cross_attention_layer},\n" \
		       f"                               feed forward layer: \n\t {self.ffn_layer},\n" \
               f"                                 3 dropout layers: \n\t{self.dropout1},\n" \
               f"                      3 layer normalization layes: \n\t{self.norm1},\n" \
		       f"using causal mask {self.use_causal} and regularizer {self.regularizer}."


class SelfTransformerStack(SequenceLayer):
    n_layers: int

    def __init__(self, n_layers: int, attn_neurons: int, n_heads: int, ffn_layer: Layer, dropout_prob: float = 0.1, pre_norm: bool = False, use_causal: bool = False, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        super().__init__([])
        self.n_layers = n_layers
        self.layers = [
            SelfTransformerLayer(attn_neurons, n_heads, ffn_layer, dropout_prob, pre_norm, use_causal, use_cache, regularizer)
            for i in range(n_layers)
        ]
    
    def __str__(self):
        return f"Self Transformer Stack Layer with n_layers={self.n_layers},\n" \
               f"\tSelf Transformer Layer: \n\t {self.layers[0]}."


class CrossTransformerStack(SequenceLayer):
    n_layers: int

    def __init__(self, n_layers: int, attn_neurons: int, n_heads: int, ffn_layer: Layer, dropout_prob: float = 0.1, pre_norm: bool = False, use_causal: bool = False, use_cache: bool = False, regularizer: BaseRegularizer = BaseRegularizer()):
        super().__init__([])
        self.n_layers = n_layers

        self.layers = [
            CrossTransformerLayer(attn_neurons, n_heads, ffn_layer, dropout_prob, pre_norm, use_causal, use_cache, regularizer)
            for i in range(n_layers)
        ]
    
    def __str__(self):
            return f"Cross Transformer Stack Layer with n_layers={self.n_layers},\n" \
                   f"\tCross Transformer Layer: \n\t {self.layers[0]}."