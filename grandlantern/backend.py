# grandlantern/backend.py
import os
import numpy as _np_orig

# --- 1. Проверка cupy один раз при импорте модуля ---
_cupy = None
_cupyx = None
_GPU_AVAILABLE = False

try:
    import cupy as _cupy
    import cupyx as _cupyx
    if getattr(_cupy, '__file__', None) is None:
        raise ImportError("namespace package")
    if not hasattr(_cupy, 'ndarray'):
        raise ImportError("incomplete")
    _ = _cupy.zeros(1)                # реальная аллокация — ловит "no CUDA"
    del _
    _GPU_AVAILABLE = True
except Exception as _e:
    _cupy = None
    _cupyx = None
    import warnings
    warnings.warn(f"CuPy unavailable ({type(_e).__name__}: {_e}). Using NumPy.", stacklevel=2)


# --- 2. Прокси-объект ---
class _Backend:
    """
    Глобальный бэкенд. Атрибуты (np.array, np.zeros, ...) динамически
    диспетчеризуются на numpy или cupy в момент вызова.
    """
    def __init__(self):
        env_device = os.environ.get('GRANDLANTERN_DEVICE', '').lower()
        if env_device == 'cpu':
            self._device = 'cpu'
        elif env_device == 'cuda' and _GPU_AVAILABLE:
            self._device = 'cuda'
        else:
            self._device = 'cuda' if _GPU_AVAILABLE else 'cpu'
        self._np = _cupy if self._device == 'cuda' else _np_orig

    @property
    def device(self):
        return self._device

    @property
    def gpu_available(self):
        return _GPU_AVAILABLE

    def use(self, device):
        """Переключить бэкенд. Вызывать в начале сессии, не в середине."""
        if device == 'cuda':
            if not _GPU_AVAILABLE:
                raise RuntimeError("CUDA not available (cupy not installed or broken)")
            self._np = _cupy
        elif device == 'cpu':
            self._np = _np_orig
        else:
            raise ValueError(f"Unknown device: {device!r}. Use 'cpu' or 'cuda'.")
        self._device = device

    def __getattr__(self, name):
        # Все np.xxx(...) идут сюда
        return getattr(self._np, name)


# --- 3. Публичный интерфейс ---
np = _Backend()
GPU_AVAILABLE = _GPU_AVAILABLE
cupyx = _cupyx


def to_numpy(x):
    """Универсальный конвертер cupy → numpy. Для тестов и отладки."""
    if hasattr(x, 'value'):
        x = x.value
    if hasattr(x, 'get'):
        return x.get()
    return x

def is_gpu_array(x):
    return _GPU_AVAILABLE and isinstance(x, _cupy.ndarray)