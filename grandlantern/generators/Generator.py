from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer, SeqToSeqLayer
from grandlantern.dataiterators import TOKEN_BOS, TOKEN_EOS

class BaseGenerator():
    def generate(self, model, X, X_mask=None):
        pass

    def __str__(self):
        return "BaseGenerator"


class AutoRegDecoderOnlyGenerator(BaseGenerator):
    token_bos: int
    token_eos: int
    max_len: int
    strategy: str
    temperature: float

    def __init__(self, token_bos: int = TOKEN_BOS, token_eos: int = TOKEN_EOS, max_len: int = 1000, strategy: str = 'greedy', temperature: float = 1.0):
        self.token_bos = token_bos
        self.token_eos = token_eos
        self.max_len = max_len
        self.strategy = strategy
        self.temperature = temperature

    def generate(self, model: Layer, X: Matrix, X_mask: Matrix = None):
        n_batches = X.shape[0]

        # Sequence
        seq = X

        # Autogenerator
        reset_cache = True
        ended = np.full((n_batches,), fill_value = False)
        for i in range(self.max_len):
            current_logits = model.decode(Y = seq, X_mask = X_mask, train_mode = False, reset_cache = reset_cache)[:, -1, :]
            reset_cache = False
            # Pick tokens
            current_token = self._pick_(current_logits).reshape((n_batches, 1))
            # Concat sequence
            seq = Matrix.concat([seq, current_token], axis=1)
            # Concat mask
            if X_mask is not None:
                new_mask = Matrix.ones((n_batches, 1), require_grad=False)
                X_mask = Matrix.concat([X_mask, new_mask], axis=1)
            
            if self.token_eos is not None:
                # EOS token masking
                seq[ended, -1] = self.token_eos
                ended = ended | (seq[ended, -1].value.flatten() == self.token_eos)
                # If all token EOS - break
                if np.all(current_token.value == self.token_eos):
                    break
        return seq

    def _pick_(self, logits):
        if (self.strategy == "greedy") or (self.temperature == 0):
            return Matrix.argmax(logits, axis=-1)
        elif self.strategy == "sample":
            probs = Matrix.safe_softmax(logits / self.temperature, axis=-1)
            idx = Matrix(np.array([np.random.choice(probs.shape[-1], p=p) for p in probs.value]))
            return idx
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")


class AutoRegEncoderDecoderGenerator(BaseGenerator):
    token_bos: int
    token_eos: int
    max_len: int
    strategy: str
    temperature: float

    def __init__(self, token_bos: int = TOKEN_BOS, token_eos: int = TOKEN_EOS, max_len: int = 1000, strategy: str = 'greedy', temperature: float = 1.0):
        self.token_bos = token_bos
        self.token_eos = token_eos
        self.max_len = max_len
        self.strategy = strategy
        self.temperature = temperature

    def generate(self, model: SeqToSeqLayer, X: Matrix, X_mask: Matrix = None):
        n_batches = X.shape[0]
        
        # Encode
        H = model.encode(X = X, X_mask = X_mask, train_mode = False, reset_cache = True)

        # BOS sequence
        seq = Matrix(np.full(shape=(X.shape[0], 1), fill_value=self.token_bos), require_grad=False)

        # Autogenerator
        reset_cache = True
        ended = np.full((n_batches,), fill_value = False)
        for i in range(self.max_len):
            current_logits = model.decode(Y = seq, H = H, X_mask = X_mask, train_mode = False, reset_cache = reset_cache)[:, -1, :]
            reset_cache = False
            # Pick tokens
            current_token = self._pick_(current_logits).reshape((n_batches, 1))
            # Concat sequence
            seq = Matrix.concat([seq, current_token], axis=1)
            
            if self.token_eos is not None:
                # EOS token masking
                seq[ended, -1] = self.token_eos
                ended = ended | (seq[ended, -1].value.flatten() == self.token_eos)
                # If all token EOS - break
                if np.all(current_token.value == self.token_eos):
                    break
        return seq

    def _pick_(self, logits):
        if self.strategy == "greedy":
            return Matrix.argmax(logits, axis=-1)
        elif self.strategy == "sample":
            probs = Matrix.safe_softmax(logits / self.temperature, axis=-1)
            idx = Matrix(np.array([np.random.choice(probs.shape[-1], p=p) for p in probs.value]))
            return idx
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

