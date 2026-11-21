import math
from copy import copy, deepcopy
from collections import defaultdict
from typing import Union, List, Tuple, Callable
from grandlantern.backend import np
from numpy import ndarray


EPS = 10e-10


class Matrix:
    """
    Matrix class for neural network computation and backpropagation.
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    Attributes:
        value (ndarray): Matrix values
        shape (Tuple): Matrix shape
        ndim (int): Number of dimensions of Matrix
        grad_ (ndarray): Self gradient value. Defaults to None.
        local_gradients_ (List[Tuple[:class:`Matrix`, function, str]]): Fuctions of local gradients to next Matrixes in computational graph. Defaults to None.
        require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.
    -------------------------------------------------------------------------------------------------------------------------------------------------------------
    """

    value: ndarray
    shape: Tuple
    ndim: int
    grad_: ndarray
    local_gradients_: List[Tuple['Matrix', Callable, str]]
    require_grad: bool

    def __init__(self, array: Union[ndarray, 'Matrix'], local_gradients: list[tuple] = None, require_grad: bool = False):
        """
        Matrix class for neural network computation and backpropagation.
        Args:
            array (Union[ndarray, Matrix]): Matrix values
            local_gradients (list[tuple], optional): Functions of local gradients to next Matrixes in computational graph. Defaults to None.
            require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.
        """
        if local_gradients is None:
            local_gradients = []
        if isinstance(array, Matrix):
            self.value = array.value
            self.local_gradients_ = array.local_gradients
        else:
            self.value = np.array(array, dtype=np.float32)
            self.local_gradients_ = local_gradients
        self.grad_ = None
        self.shape = self.value.shape
        self.ndim = self.value.ndim
        self.require_grad = require_grad
            
    @staticmethod
    def _broadcast_gradient(grad: ndarray, target_shape: Tuple)-> ndarray:
        """
        Method for broadcasting or squezing gradient shape to values shape
        Args:
            grad (ndarray): Gradient value
            target_shape (Tuple): Shape of target Matrix value

        Raises:
            ValueError: Cannot broadcast gradient to target_shape

        Returns:
            out (ndarray): Broadcasted gradient
        """
        if grad.shape == target_shape:
            return grad.copy()
        if grad.ndim == 0:
            return np.full(target_shape, grad)

        # 1. Sum of extra LEADING axes
        while grad.ndim > len(target_shape):
            grad = grad.sum(axis=0)

        # 2. Add nesessary LEADING axes
        while grad.ndim < len(target_shape):
            grad = grad[np.newaxis, ...]

        # 3. Sum on axes, where target.shape = 1, grad.shape > 1
        sum_axes = tuple(
            i for i, (g, t) in enumerate(zip(grad.shape, target_shape))
            if t == 1 and g > 1
        )
        if sum_axes:
            grad = grad.sum(axis=sum_axes, keepdims=True)

        # 4. Check of shape conditions
        for g, t in zip(grad.shape, target_shape):
            if g != t and g != 1:
                raise ValueError(
                    f"Cannot broadcast grad {grad.shape} to {target_shape}"
                )

        return np.broadcast_to(grad, target_shape).copy()

    def __add__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix add to Matrix or np.ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to add

        Returns:
            out (Matrix): self + other
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)

        self_val = self.value
        other_val = other.value
        new_value = self_val + other_val
        new_local_gradients = []
        new_require_grad = self.require_grad or other.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Self gradient function of __add__ operation 
                - d(f(x + y)) / dx = df / d(x + y) * d(x + y) / dx = df / d(x + y) 
                Args:
                    grad (ndarray): Input gradient df / d(x + y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                return Matrix._broadcast_gradient(grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'add'))

        if other.require_grad:
            def grad_other(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Other gradient function of __add__ operation 
                - d(f(x + y)) / dy = df / d(x + y) * d(x + y) / dy = df / d(x + y) 
                Args:
                    grad (ndarray): Input gradient df / d(x + y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Other gradient
                """
                return Matrix._broadcast_gradient(grad, other_val.shape)
            
            new_local_gradients.append((other, grad_other, 'add'))
        
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __sub__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix substraction from Martix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to substract

        Returns:
            out (Matrix): self - other
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)

        self_val = self.value
        other_val = other.value
        new_value = self_val - other_val
        new_local_gradients = []
        new_require_grad = self.require_grad or other.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Self gradient function of __sub__ operation 
                - d(f(x - y)) / dx = df / d(x - y) * d(x - y) / dx = df / d(x - y) 
                Args:
                    grad (ndarray): Input gradient df / d(x - y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                return Matrix._broadcast_gradient(grad, self_val.shape)
        
            new_local_gradients.append((self, grad_self, 'sub'))

        if other.require_grad:
            def grad_other(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Other gradient function of __sub__ operation 
                - d(f(x - y)) / dy = df / d(x - y) * d(x - y) / dy = df / d(x - y) * -1. 
                Args:
                    grad (ndarray): Input gradient df / d(x - y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Other gradient
                """
                return Matrix._broadcast_gradient(-grad, other_val.shape)
            
            new_local_gradients.append((other, grad_other, 'sub'))
        
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __mul__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Element wise Matrix multiplication with Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to multiply

        Returns:
            out (Matrix): self * other
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)

        self_val = self.value
        other_val = other.value
        new_value = self_val * other_val
        new_local_gradients = []
        new_require_grad = self.require_grad or other.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Self gradient function of __mul__ operation 
                - d(f(x * y)) / dx = df / d(x * y) * d(x * y) / dx = df / d(x * y) * y 
                Args:
                    grad (ndarray): Input gradient df / d(x * y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                return Matrix._broadcast_gradient(grad * other_val, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'mul'))

        if other.require_grad:
            def grad_other(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Other gradient function of __mul__ operation 
                - d(f(x * y)) / dy = df / d(x * y) * d(x * y) / dy = df / d(x * y) * x 
                Args:
                    grad (ndarray): Input gradient df / d(x * y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Other gradient
                """
                return Matrix._broadcast_gradient(grad * self_val, other_val.shape)
            
            new_local_gradients.append((other, grad_other, 'mul'))
        
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __truediv__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Element wise Matrix division on Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to devide on

        Returns:
            out (Matrix): self / other
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)

        self_val = self.value
        other_val = other.value
        new_value = self_val / other_val
        new_local_gradients = []
        new_require_grad = self.require_grad or other.require_grad
            
        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Self gradient function of __truediv__ operation 
                - d(f(x / y)) / dx = df / d(x / y) * d(x / y) / dx = df / d(x * y) * 1 / y 
                Args:
                    grad (ndarray): Input gradient df / d(x / y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                new_grad = grad / other_val
                return Matrix._broadcast_gradient(new_grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'div'))

        if other.require_grad:
            def grad_other(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Other gradient function of __truediv__ operation 
                - d(f(x / y)) / dy = df / d(x / y) * d(x / y) / dy = df / d(x / y) * -x / y^2
                Args:
                    grad (ndarray): Input gradient df / d(x * y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Other gradient
                """
                new_grad = -grad * self_val / (other_val ** 2)
                return Matrix._broadcast_gradient(new_grad, other_val.shape)
            
            new_local_gradients.append((other, grad_other, 'div'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __radd__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix reverce add to Matrix or np.ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to add
        
        Returns:
            out (Matrix): other + self
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)
        return other + self

    def __rsub__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix reverce substraction from Martix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to substract from
        
        Returns:
            out (Matrix): other - self
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)
        return other - self

    def __rmul__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Element wise Matrix reverce multiplication with Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to multiply

        Returns:
            out (Matrix): other * self
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)
        return other * self

    def __rtruediv__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Element wise Matrix reverse division on Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to devide on

        Returns:
            out (Matrix): other / self
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)
        return other / self

    def __neg__(self) -> 'Matrix':
        """
        Negate Matrix 
        Returns:
            out (Matrix): -self
        """
        self_val = self.value
        new_value = -self.value
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val) -> ndarray:
                """
                Self gradient function of __neg__ operation 
                - d(f(-x)) / dx = df / d(-x) * d(-x) / dx = df / d(x) * -1. 
                Args:
                    grad (ndarray): Input gradient df / d(-x)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                return Matrix._broadcast_gradient(-grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'neg'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __matmul__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix multiplication on Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to make matmul

        Returns:
            out (Matrix): Matmul of self and other (self @ other)
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)

        self_val = self.value
        other_val = other.value
        new_value = self_val @ other_val
        new_local_gradients = []
        new_require_grad = self.require_grad or other.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Self gradient function of __matmul__ operation 
                - d(f(x @ y)) / dx = df / d(x @ y) @ d(x @ y) / dx = df / d(x @ y) @ y.T
                Args:
                    grad (ndarray): Input gradient df / d(x * y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                if self_val.ndim == 1:
                    new_grad = grad @ other_val.T
                else:
                    new_grad = grad @ np.moveaxis(other_val, -1, -2)
                return Matrix._broadcast_gradient(new_grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'matmul'))

        if other.require_grad:
            def grad_other(grad: ndarray, self_val: ndarray = self_val, other_val: ndarray = other_val) -> ndarray:
                """
                Other gradient function of __matmul__ operation 
                - d(f(x @ y)) / dy = df / d(x @ y) @ d(x @ y) / dy = x.T @ df / d(x @ y)
                Args:
                    grad (ndarray): Input gradient df / d(x @ y)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    other_val (ndarray, optional): Other value - y. Defaults to other_val.

                Returns:
                    out_grad (ndarray): Other gradient
                """
                if self_val.ndim == 1:
                    new_grad = np.outer(self_val, grad)
                else:
                    new_grad = np.moveaxis(self_val, -1, -2) @ grad
                return Matrix._broadcast_gradient(new_grad, other_val.shape)
            
            new_local_gradients.append((other, grad_other, 'matmul'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __rmatmul__(self, other: Union['Matrix', ndarray]) -> 'Matrix':
        """
        Matrix reverse multiplication on Matrix or ndarray
        Args:
            other (Union[Matrix, ndarray]): Matrix or array to make matmul
        
        Returns:
            out (Matrix): Matmul of other and self (other @ self)
        """
        if not isinstance(other, Matrix):
            other = Matrix(other)
        return other @ self

    def __pow__(self, power: float) -> 'Matrix':
        """
        Element wise power Matrix operation
        Args:
            power (float): Power of operation

        Returns:
            out (Matrix): self ^ power
        """
        self_val = self.value
        new_value = self_val ** power
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, power: float = power) -> ndarray:
                """
                Self gradient function of __power__ operation 
                - d(f(x^p)) / dx = df / d(x^p) * d(x^p) / dx = df / d(x^p) * p * x^(p-1) 
                Args:
                    grad (ndarray): Input gradient df / d(x^p)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    power (float, optional): Power value - p. Defaults to power.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                new_grad = grad * power * (self_val ** (power - 1))
                return Matrix._broadcast_gradient(new_grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'pow'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __abs__(self) -> 'Matrix':
        """
        Absolute all elements of Matrix
        Returns:
            out (Matrix): Absolute of Matrix
        """
        self_val = self.value
        new_value = np.abs(self_val)
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad, self_val: ndarray = self_val) -> ndarray:
                """
                Self gradient function of __abs__ operation 
                - d(f(|x|)) / dx = df / d(|x|) * d(|x|) / dx = df / d(|x|) * sign(x) 
                Args:
                    grad (ndarray): Input gradient df / d(|x|)
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                new_grad = grad * np.sign(self_val)
                return Matrix._broadcast_gradient(new_grad, self_val.shape)
            
            new_local_gradients.append((self, grad_self, 'abs'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def reshape(self, shape: Tuple[int]) -> 'Matrix':
        """
        Reshape matrix to new shape size
        Args:
            shape (Tuple[int]): New shape of Matrix

        Returns:
            out (Matrix): Reshaped Matrix
        """
        self_val = self.value
        new_value = self_val.reshape(shape)
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad, self_val: ndarray = self_val) -> ndarray:
                """
                Self gradient function of reshape operation. Just reshape gradient back to self_val shape 
                Args:
                    grad (ndarray): Input gradient df / d(reshape(x))
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                new_grad = grad.reshape(self_val.shape)
                return new_grad
            
            new_local_gradients.append((self, grad_self, 'reshape'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def transpose(self, axes: Tuple[int] = None) -> 'Matrix':
        """
        Transpose Matrix by axes. If no axes provided, transpose last 2 axes of Matrix. If Matrix ndim < 2 return self.
        Args:
            axes (Tuple[int]): Axes to permute. Default to None
        Returns:
            out (Matrix): Transposed Matrix
        """
        if (self.ndim < 2):
            return self

        self_val = self.value
        if axes is None:
            # Generate axes [0, 1, ..., N - 3, N - 1, N - 2]
            axes = tuple(range(self.ndim - 2)) + (-1, -2)
        # Make all positive axes
        axes = tuple(map(lambda axis: axis + self.ndim if axis < 0 else axis, axes))

        new_value = np.transpose(self_val, axes)
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad: ndarray, self_val: ndarray = self_val, axes: Tuple[int] = axes):
                """
                Self gradient function of transpose operation. Just transpose gradient back to original shape
                Args:
                    grad (ndarray): Input gradient df / d(transpose(x))
                    self_val (ndarray, optional): Self value - x. Defaults to self_val.
                    axes (Tuple[int], optional): Axes of tranposed. Defaults to axes.

                Returns:
                    out_grad (ndarray): Self gradient
                """
                old_axes = tuple(np.argsort(axes).tolist())
                return np.transpose(grad, old_axes)
            
            new_local_gradients.append((self, grad_self, 'transpose'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def T(self) -> 'Matrix':
        """
        Transpose last 2 axes of Matrix
        Returns:
            out (Matrix): Transposed Matrix
        """
        return self.transpose()

    @classmethod
    def zeros(cls, shape: Tuple[int], require_grad: bool = False) -> 'Matrix':
        """
        Create full zeros Matrix
        Args:
            shape (Tuple[int]): Shape of zeros Matrix
            require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.

        Returns:
            out (Matrix): Zeros Matrix
        """
        new_value = np.zeros(shape)
        return Matrix(new_value, require_grad=require_grad)

    @classmethod
    def ones(cls, shape: Tuple[int], require_grad: bool = False) -> 'Matrix':
        """
        Create Matrix full of ones
        Args:
            shape (Tuple[int]): Shape of one Matrix
            require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.
        
        Returns:
            out (Matrix): Matrix of ones
        """
        new_value = np.ones(shape)
        return Matrix(new_value, require_grad=require_grad)

    @classmethod
    def normal(cls, shape: Tuple[int], mean: float = 0, std: float = 1, require_grad: bool = False) -> 'Matrix':
        """
        Create Matrix with normally distributed random numbers of shape
        Args:
            shape (Tuple[int]): Shape of normal Matrix
            mean (float, optional): Mean of normal distribution. Defaults to 0.
            std (float, optional): Standard variation of normal distribution. Defaults to 1.
            require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.

        Returns:
            out (Matrix): Normally distributed Matrix
        """
        new_value = np.random.normal(loc=mean, scale=std, size=shape)
        return Matrix(new_value, require_grad=require_grad)

    @classmethod
    def uniform(cls, shape: Tuple[int], low: float = -1, high: float = 1, require_grad: bool = False):
        """
        Create Matrix with uniform distributed random numbers of shape
        Args:
            shape (Tuple[int]): Shape of normal Matrix
            low (float, optional): Low border of uniform distribution. Defaults to -1.
            high (float, optional): High border of uniform distribution. Defaults to 1.
            require_grad (bool, optional): Is required to compute gradients for this Matrix. Defaults to False.

        Returns:
            out (Matrix): Uniform distributed Matrix
        """
        new_value = np.random.uniform(low=low, high=high, size=shape)
        return Matrix(new_value, require_grad=require_grad)

    @classmethod
    def stack(cls, stack_list: List['Matrix'], axis: int = 0) -> 'Matrix':
        """
        Stack Matrixes from list along axis (with axis creation)
        Args:
            stack_list (List[Matrix]): Stack list of Matrixes
            axis (int, optional): Axis to stack along. Defaults to 0.

        Raises:
            ValueError: Empty concat list
            ValueError: All Matrixes must have same ndim
            ValueError: All Matrixes must be compatible shape

        Returns:
            out (Matrix): Stacked Matrix
        """
        if not stack_list:
            raise ValueError("concat_list cannot be empty")
        ndims = stack_list[0].ndim
        
        full_shape = list(stack_list[0].shape)
        full_shape.insert(axis, len(stack_list))
        new_shape = list(stack_list[0].shape)
        new_shape.insert(axis, 1)
        new_value = np.zeros(shape=full_shape)

        new_local_gradients = []
        new_require_grad = False
        for i in range(len(stack_list)):
            if (stack_list[i].ndim != ndims):
                raise ValueError(f"All tensors must have same ndim: {ndims} vs {stack_list[i].ndim}")
            if stack_list[i].shape != stack_list[0].shape:
                raise ValueError(f"Incompatible shapes: {stack_list[i].shape} vs {stack_list[0].shape}")
                
            obj_val = stack_list[i].value

            slices = [slice(None) for _ in range(ndims)]
            slices.insert(axis, slice(i, i + 1, None))
            tuple_slices = tuple(slices)

            new_value[tuple_slices] = obj_val.reshape(new_shape)

            if (stack_list[i].require_grad):
                def grad_obj(grad: ndarray, obj_val: ndarray = obj_val, tuple_slices: Tuple[int] = tuple_slices) -> ndarray:
                    """
                    Stack element gradient. It is just corresponding slice from big gradient.
                    Args:
                        grad (ndarray): Input gradient df / d(stack(x))
                        obj_val (ndarray, optional): Object value - x[i]. Defaults to obj_val.
                        tuple_slices (Tuple[int], optional): Slice for object of big Matrix. Defaults to tuple_slices.

                    Returns:
                        out_grad (ndarray): Object gradient
                    """
                    new_grad = grad[tuple_slices]
                    return new_grad.reshape(obj_val.shape)

                new_require_grad = True
                new_local_gradients.append((stack_list[i], grad_obj, 'stack'))

        return Matrix(new_value, new_local_gradients, new_require_grad)
    
    @classmethod
    def concat(cls, concat_list: List['Matrix'], axis: int = -1) -> 'Matrix':
        """
        Concatinate Matrix along axis (without axis creation)
        Args:
            concat_list (List[Matrix]): List of Matrixes to concat
            axis (int, optional): Axis to concat along. Defaults to -1.

        Raises:
            ValueError: Empty concat list
            ValueError: All Matrixes must have same ndim
            ValueError: All Matrixes must be compatible shape

        Returns:
            out (Matrix): Concatinated Matrix
        """
        if not concat_list:
            raise ValueError("concat_list cannot be empty")

        ndims = concat_list[0].ndim
        if axis < 0:
            axis = ndims + axis

        full_shape = list(concat_list[0].shape)
        full_shape[axis] = sum(obj.shape[axis] for obj in concat_list)
        full_shape = tuple(full_shape)
        new_value = np.zeros(shape=full_shape)
        
        new_local_gradients = []
        new_require_grad = False
        start = 0
        for i in range(len(concat_list)):
            if (concat_list[i].ndim != ndims):
                raise ValueError(f"All tensors must have same ndim: {ndims} vs {concat_list[i].ndim}")
            for ax in range(ndims):
                if ax != axis and concat_list[i].shape[ax] != concat_list[0].shape[ax]:
                    raise ValueError(f"Incompatible shapes: {concat_list[i].shape} vs {concat_list[0].shape}")
                
            obj_val = concat_list[i].value

            end = start + concat_list[i].shape[axis]
            slices = [slice(None) for _ in range(ndims)]
            slices[axis] = slice(start, end, None)
            tuple_slices = tuple(slices)

            new_value[tuple_slices] = obj_val

            if (concat_list[i].require_grad):
                def grad_obj(grad: ndarray, obj_val: ndarray = obj_val, tuple_slices: Tuple[int] = tuple_slices) -> ndarray:
                    """
                    Concat element gradient. It is just corresponding slice from big gradient.
                    Args:
                        grad (ndarray): Input gradient df / d(stack(x))
                        obj_val (ndarray, optional): Object value - x[i]. Defaults to obj_val.
                        tuple_slices (Tuple[int], optional): Slice for object of big Matrix. Defaults to tuple_slices.

                    Returns:
                        out_grad (ndarray): Object gradient
                    """
                    new_grad = grad[tuple_slices]
                    return new_grad.copy()
                
                new_local_gradients.append((concat_list[i], grad_obj, 'concat'))
                new_require_grad = True
            start = end

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def sin(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise sinus Matrix
        Args:
            obj (Matrix): Input Matrix

        Returns:
            out (Matrix): Sinus of input Matrix
        """
        obj_val = obj.value
        new_value = np.sin(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad: ndarray, obj_val: ndarray = obj_val) -> ndarray:
                """
                Object gradient function of sinus operation 
                - d(f(sin(x))) / dx = df / d(sin(x)) * d(sin(x)) / dx = df / d(sin(x)) * cos(x) 
                Args:
                    grad (ndarray): Input gradient df / d(sin(x))
                    obj_val (ndarray, optional): Object value - x. Defaults to obj_val.

                Returns:
                    out_grad (ndarray): Object gradient
                """
                new_grad = grad * np.cos(obj_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'sin'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def cos(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise cosinus Matrix
        Args:
            obj (Matrix): Input Matrix

        Returns:
            out (Matrix): Cosinus of input Matrix
        """
        obj_val = obj.value
        new_value = np.cos(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad: ndarray, obj_val: ndarray = obj_val) -> ndarray:
                """
                Object gradient function of cosinus operation 
                - d(f(cos(x))) / dx = df / d(cos(x)) * d(cos(x)) / dx = df / d(cos(x)) * -sin(x) 
                Args:
                    grad (ndarray): Input gradient df / d(cos(x))
                    obj_val (ndarray, optional): Object value - x. Defaults to obj_val.

                Returns:
                    out_grad (ndarray): Object gradient
                """
                new_grad = -grad * np.sin(obj_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'cos'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def exp(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise exponent Matrix
        Args:
            obj (Matrix): Input Matrix

        Returns:
            out (Matrix): Exponent of input Matrix
        """
        obj_val = obj.value
        new_value = np.exp(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad: ndarray, obj_val: ndarray = obj_val) -> ndarray:
                """
                Object gradient function of exponent operation 
                - d(f(exp(x))) / dx = df / d(exp(x)) * d(exp(x)) / dx = df / d(exp(x)) * exp(x) 
                Args:
                    grad (ndarray): Input gradient df / d(exp(x))
                    obj_val (ndarray, optional): Object value - x. Defaults to obj_val.

                Returns:
                    out_grad (ndarray): Object gradient
                """
                new_grad = grad * np.exp(obj_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'exp'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def log(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise logarithm Matrix
        Args:
            obj (Matrix): Input Matrix

        Returns:
            out (Matrix): Logarithm of input Matrix
        """
        obj_val = obj.value
        new_value = np.log(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad: ndarray, obj_val: ndarray = obj_val) -> ndarray:
                """
                Object gradient function of logarithm operation 
                - d(f(log(x))) / dx = df / d(log(x)) * d(log(x)) / dx = df / d(log(x)) * 1 / x
                Args:
                    grad (ndarray): Input gradient df / d(log(x))
                    obj_val (ndarray, optional): Object value - x. Defaults to obj_val.

                Returns:
                    out_grad (ndarray): Object gradient
                """
                new_grad = grad / obj_val
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'log'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def sqrt(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise square root Matrix
        Args:
            obj (Matrix): Input Matrix

        Returns:
            out (Matrix): Square root of input Matrix
        """
        obj_val = obj.value
        new_value = np.sqrt(obj.value)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad: ndarray, obj_val: ndarray = obj_val) -> ndarray:
                """
                Object gradient function of sqrt operation 
                - d(f(sqrt(x))) / dx = df / d(sqrt(x)) * d(sqrt(x)) / dx = df / d(sqrt(x)) * 1 / (2 * sqrt(x))
                Args:
                    grad (ndarray): Input gradient df / d(sqrt(x))
                    obj_val (ndarray, optional): Object value - x. Defaults to obj_val.

                Returns:
                    out_grad (ndarray): Object gradient
                """
                new_grad = grad / (2 * np.sqrt(obj_val) + EPS)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'sqrt'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def sum(cls, obj: 'Matrix', axis: int = None, keepdims: bool = False) -> 'Matrix':
        """
        Sum of elements (may be along axis)
        Args:
            obj (Matrix): Matrix to sum
            axis (int, optional): Axis to sum elements. Defaults to None.
            keepdims (bool, optional): Keep dimension after calculating. Defaults to False.

        Returns:
            out (Matrix): Matrix with sum
        """
        obj_val = obj.value
        new_value = np.sum(obj_val, axis=axis, keepdims=keepdims)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            if keepdims:
                def grad_obj(grad, obj_val=obj_val):
                    return Matrix._broadcast_gradient(grad, obj_val.shape)
                
            else:
                def grad_obj(grad, obj_val=obj_val, axis=axis):
                    if axis is None:
                        return  grad * np.ones_like(obj_val)
                    else:
                        if isinstance(axis, int):
                            axis = (axis,)
                        for ax in sorted(axis):
                            grad = np.expand_dims(grad, axis=ax)
                        return np.broadcast_to(grad, obj_val.shape)
                    
            new_local_gradients.append((obj, grad_obj, 'sum'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def mean(cls, obj: 'Matrix', axis: int = None, keepdims: bool = False) -> 'Matrix':
        """
        Mean of elements (may be along axis)
        Args:
            obj (Matrix): Matrix to calculate mean
            axis (int, optional): Axis to calculate mean elements. Defaults to None.
            keepdims (bool, optional): Keep dimension after calculating. Defaults to False.

        Returns:
            out (Matrix): Matrix with mean
        """
        if axis is not None:
            n_elements = obj.shape[axis]
        else:
            n_elements = math.prod(obj.shape)
        return Matrix.sum(obj, axis=axis, keepdims=keepdims) / n_elements

    @classmethod
    def std(cls, obj: 'Matrix', axis: int = None, keepdims: bool = False) -> 'Matrix':
        """
        Standart variation of elements (may be along axis)
        Args:
            obj (Matrix): Matrix to calculate standart variation
            axis (int, optional): Axis to calculate standart variation elements. Defaults to None.
            keepdims (bool, optional): Keep dimension after calculating. Defaults to False.

        Returns:
            out (Matrix): Matrix with standart variation
        """
        # Всегда используем keepdims=True для промежуточных операций
        mean = Matrix.mean(obj, axis=axis, keepdims=True)
        sub = obj - mean
        square_sub = sub ** 2
        sum_square = Matrix.mean(square_sub, axis=axis, keepdims=True)
        std = Matrix.sqrt(sum_square)
        
        if not keepdims and axis is not None:
            # Убираем оси, по которым усредняли
            axes = axis if isinstance(axis, (tuple, list)) else (axis,)
            new_shape = list(std.shape)
            for ax in sorted(axes, reverse=True):
                del new_shape[ax]
            std = std.reshape(new_shape)

        return std

    @classmethod
    def take_along_axis(cls, obj: 'Matrix', idx: Union['Matrix', ndarray], axis: int = -1) -> 'Matrix':
        """
        Take elements from Matrix by indexes along axis
        Args:
            obj (Matrix): Matrix take elements from.
            idx (Union[Matrix, ndarray]): Indexes of elements to take.
            axis (int, optional): Axis along which take indexes. Defaults to -1.

        Returns:
            out (Matrix): Elements of Matrix by indexes
        """
        obj_val = obj.value
        idx_val = idx.value.astype(int) if isinstance(idx, Matrix) else np.array(idx).astype(int)
        
        ndim = obj_val.ndim
        if axis < 0:
            axis = ndim + axis

        idx_val = np.expand_dims(idx_val, axis=axis)
        new_value = np.squeeze(np.take_along_axis(obj_val, idx_val, axis), axis=axis)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, idx_val = idx_val, axis=axis):
                new_grad = np.zeros(shape=obj_val.shape)
                grad_exp = np.expand_dims(grad, axis)
                np.put_along_axis(new_grad, idx_val, grad_exp, axis=axis)
                return new_grad

            new_local_gradients.append((obj, grad_obj, 'take_along_axis'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def argmax(cls, obj: 'Matrix', axis: int = None, keepdims: bool = False) -> 'Matrix':
        """
        Indexes of maximum element in Matrix (not gradient function).
        Args:
            obj (Matrix): Matrix to find argmax from
            axis (int, optional): Axis for argmax. Defaults to None.
            keepdims (bool, optional): Keep dimension after calculating. Defaults to False.

        Returns:
            out (Matrix): Matrix of indexes of maximum element.
        """
        return Matrix(np.argmax(obj.value, axis=axis, keepdims=keepdims), require_grad=False)
    
    @classmethod
    def argmin(cls, obj: 'Matrix', axis: int = None, keepdims: bool = False) -> 'Matrix':
        """
        Indexes of minimum element in Matrix (not gradient function).
        Args:
            obj (Matrix): Matrix to find argmin from
            axis (int, optional): Axis for argmin. Defaults to None.
            keepdims (bool, optional): Keep dimension after calculating. Defaults to False.

        Returns:
            out (Matrix): Matrix of indexes of minimum element.
        """
        return Matrix(np.argmin(obj.value, axis=axis, keepdims=keepdims), require_grad=False)

    @classmethod
    def max(cls, obj: 'Matrix', axis: int = None) -> 'Matrix':
        """
        Maximum element of Matrix (may be along axis)
        Args:
            obj (Matrix): Matrix to take maximum from
            axis (int, optional): Axis to take maximun along. Defaults to None.

        Returns:
            out (Matrix): Maximum of Matrix
        """
        raw_idx = Matrix.argmax(obj, axis=axis)
        if axis is None:
            idx = np.unravel_index(int(raw_idx.value), obj.value.shape)
            return obj[idx]
        else:
            return Matrix.take_along_axis(obj, raw_idx, axis)
    
    @classmethod
    def min(cls, obj, axis = None):
        """
        Minimum element of Matrix (may be along axis)
        Args:
            obj (Matrix): Matrix to take minimum from
            axis (int, optional): Axis to take minimum along. Defaults to None.

        Returns:
            out (Matrix): Minimum of Matrix
        """
        raw_idx = Matrix.argmin(obj, axis=axis)
        if axis is None:
            idx = np.unravel_index(int(raw_idx.value), obj.value.shape)
            return obj[idx]
        else:
            return Matrix.take_along_axis(obj, raw_idx, axis)

    @classmethod
    def sigmoid(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise sigmoid function (sigmoid = 1 / (1 + e^x)) for Matrix
        Args:
            obj (Matrix): Matrix to calculate sigmoid

        Returns:
            out (Matrix): Sigmoided Matrix
        """
        obj_val = obj.value
        new_value = 1 / (1 + np.exp(-1 * obj.value))
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, new_val=new_value):
                new_grad = grad * new_val * (1 - new_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'sigmoid'))
        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def sign(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise sign function 
        - f(x) = 1, x > 0;
        - f(x) = -1, x < 0;
        - f(0) = 0; \n 
        for Matrix
        Args:
            obj (Matrix): Matrix to calculate sign

        Returns:
            out (Matrix): Signed Matrix
        """
        obj_val = obj.value
        new_value = np.sign(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val):
                new_grad = np.zeros((obj_val.shape))
                return new_grad
            
            new_local_gradients.append((obj, grad_obj, 'sign'))
            
        return Matrix(new_value, require_grad=new_require_grad)

    @classmethod
    def relu(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise ReLU function 
        - f(x) = x, x >= 0;
        - f(x) = 0, x < 0; \n 
        for Matrix
        Args:
            obj (Matrix): Matrix to calculate ReLU

        Returns:
            out (Matrix): ReLU Matrix
        """
        obj_val = obj.value
        zeros = np.zeros(obj.shape)
        new_value = np.maximum(zeros, obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, new_val=new_value):
                new_grad = grad * np.sign(new_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'relu'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def lrelu(cls, obj: 'Matrix', alpha: float) -> 'Matrix':
        """
        Element wise Leaky ReLU function 
        - f(x) = x, x >= 0;
        - f(x) = alpha * x, x < 0; \n 
        for Matrix
        Args:
            obj (Matrix): Matrix to calculate ReLU
            alpha (float): Leaky ReLU coefficient

        Returns:
            out (Matrix): Leaky ReLU Matrix
        """
        obj_val = obj.value
        new_value = np.maximum(alpha * obj_val, obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, new_val=new_value):
                sign = np.sign(new_val)
                sign[sign == 0] = alpha
                new_grad = grad * sign
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'lrelu'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def tanh(cls, obj: 'Matrix') -> 'Matrix':
        """
        Element wise hyperbolic tangent function:
            f(x) = tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
        Args:
            obj (Matrix): Matrix to calculate tanh

        Returns:
            out (Matrix): Tanh Matrix
        """
        obj_val = obj.value
        new_value = np.tanh(obj_val)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, new_val=new_value):
                new_grad = grad * (1 + new_val) * (1 - new_val)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'tanh'))
            
        return Matrix(new_value, new_local_gradients, new_require_grad)

    @classmethod
    def softmax(cls, obj: 'Matrix', axis: int = -1) -> 'Matrix':
        """
        Softmax function of Matrix, transforming logits to probas:
            f(x) = softmax(x) = exp(x) / sum(exp(x))
        Args:
            obj (Matrix): Matrix of logits
            axis (int, optional): Axis of softmax. Defaults to -1.

        Returns:
            out (Matrix): Probas for classes, based on logits
        """
        obj_val = obj.value
        new_value = np.exp(obj_val) / np.sum(np.exp(obj_val), axis=axis, keepdims=True)
        new_local_gradients = []
        new_require_grad = obj.require_grad

        if obj.require_grad:
            def grad_obj(grad, obj_val = obj_val, new_val=new_value, axis=axis):
                sum_grad_y = np.sum(grad * new_val, axis=axis, keepdims=True)
                new_grad = new_val * (grad - sum_grad_y)
                return Matrix._broadcast_gradient(new_grad, obj_val.shape)
            
            new_local_gradients.append((obj, grad_obj, 'softmax'))
            
        return Matrix(new_value, new_local_gradients, new_require_grad)
    
    @classmethod
    def safe_softmax(cls, obj: 'Matrix', axis: int = -1) -> 'Matrix':
        """
        Numerically stable softmax function of Matrix, transforming logits to probas:
            f(x) = softmax(x) = exp(x) / sum(exp(x))
        Args:
            obj (Matrix): Matrix of logits
            axis (int, optional): Axis of softmax. Defaults to -1.

        Returns:
            out (Matrix): Probas for classes, based on logits
        """
        sub = Matrix(np.max(obj.value, axis=axis, keepdims=True))
        return Matrix.softmax(obj - sub, axis=axis)

    @classmethod
    def conv2d(cls, matrix, kernel, dilation):

        def convolution(matrix, kernel, dilation):
            x_steps = (matrix.shape[2] - kernel.shape[2] + 1) // dilation[0]
            y_steps = (matrix.shape[3] - kernel.shape[3] + 1) // dilation[1]
            conv = np.zeros((matrix.shape[0], kernel.shape[1], x_steps, y_steps))
            for i in range(x_steps):
                for j in range(y_steps):
                    for c in range(kernel.shape[1]):
                        x_slice = slice(i * dilation[0], i * dilation[0] + kernel.shape[2])
                        y_slice = slice(j * dilation[1], j * dilation[1] + kernel.shape[3])
                        conv[:, c, i, j] = np.sum(matrix[:, :, x_slice, y_slice] * kernel[:, c, :, :])
            return conv

        def grad_dilate(grad, dilation):
            new_grad = np.zeros(
                (grad.shape[0], grad.shape[1], dilation[0] * grad.shape[2], dilation[1] * grad.shape[3]))
            new_grad[:, :, ::dilation[0], ::dilation[1]] = grad
            return new_grad

        def grad_pad(grad, matrix):
            pad_x = matrix.shape[2] - grad.shape[2]
            pad_y = matrix.shape[3] - grad.shape[3]
            return np.pad(grad, ((0, 0), (0, 0), (pad_x, pad_x), (pad_y, pad_y)))

        new_value = convolution(matrix.value, kernel.value, dilation)
        new_local_gradients = []
        new_require_grad = matrix.require_grad or kernel.require_grad

        if matrix.require_grad:
            new_local_gradients.append(
                (matrix, lambda x: convolution(
                    grad_pad(grad_dilate(x, dilation), matrix),
                    kernel.value[:, :, ::-1, ::-1].reshape(kernel.shape[1], kernel.shape[0], kernel.shape[2],
                                                           kernel.shape[3]),
                    dilation=(1, 1))[:, :, ::-1, ::-1],
                 'conv2d')
            )
        if kernel.require_grad:
            new_local_gradients.append(
                (kernel, lambda x: convolution(
                    matrix.value.reshape(matrix.shape[1], matrix.shape[0], matrix.shape[2], matrix.shape[3]),
                    grad_dilate(x[:, :, ::-1, ::-1], dilation),
                    dilation=(1, 1)),
                 'conv2d')
            )
        return Matrix(new_value, new_local_gradients, new_require_grad)

    def backward(self, verbose: bool = False) -> None:
        """
        Calculate gradients for all Matrixes in graph that require gradient and write it in Matrix.grad_ using Kahn topology sort algorithm
        Args:
            verbose (bool, optional): Verbose all gradient operations. Defaults to False.
        """
         # --- Step 1: Calculate number of paths to nodes (Iterative DFS) ---
        dependencies = defaultdict(int)    # Number of dependencies of Matrix node
        visited = {self}
        stack = [self]

        while stack:
            current = stack.pop()
            for parent, _, _ in current.local_gradients_:
                dependencies[parent] += 1
                if parent not in visited:
                    visited.add(parent)
                    stack.append(parent)

        # --- Step 2: Compute grads using number of paths ---
        self.grad_ = np.ones_like(self.value)
        stack = [self]

        while stack:
            current = stack.pop()
            current_grad = current.grad_

            for parent, grad_fn, operation in current.local_gradients_:
                if verbose:
                    print(f"Calculate {operation} gradient for {parent} from {current}")

                parent_grad = grad_fn(current_grad)
                if parent.grad_ is None:
                    parent.grad_ = parent_grad
                else:
                    parent.grad_ = parent.grad_ + parent_grad

                dependencies[parent] -= 1
                # Add only when all dependencies are processed
                if dependencies[parent] == 0:
                    stack.append(parent)
        return

    def __getitem__(self, idx):
        self_val = self.value
        new_value = self.value[idx]
        new_local_gradients = []
        new_require_grad = self.require_grad

        if self.require_grad:
            def grad_self(grad, self_val = self_val, idx = idx):
                new_grad = np.zeros((self_val.shape))
                new_grad[idx] = grad
                return new_grad
            
            new_local_gradients.append((self, grad_self, 'getitem'))

        return Matrix(new_value, new_local_gradients, new_require_grad)

    def __setitem__(self, key, item):
        if isinstance(item, Matrix):
            self.value[key] = item.value
            if item.require_grad:
                raise AttributeError("No gradient operation is allowed")
        else:
            self.value[key] = np.array(item)
        return

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def __repr__(self):
        return f"{self.value}"

    def __str__(self):
        return f"{self.value}"
