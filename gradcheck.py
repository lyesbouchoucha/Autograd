"""Numerical check of the gradients computed by the engine.

Each partial derivative is estimated with the central difference

    df/dx ~ (f(x + h) - f(x - h)) / (2h),

whose error is of order h^2, and compared with the gradient from backward().
"""

import numpy as np


def numerical_gradient(f, tensor, h=1e-5):
    """Estimate the gradient of f with respect to tensor.data, entry by entry.

    `f` takes no argument and returns a scalar Tensor computed from the
    current values of `tensor.data`.
    """
    grad = np.zeros(tensor.data.shape)
    for index in np.ndindex(tensor.data.shape):
        original = tensor.data[index]

        tensor.data[index] = original + h
        f_plus = f().data.item()
        tensor.data[index] = original - h
        f_minus = f().data.item()

        # Restore the entry before moving to the next one.
        tensor.data[index] = original
        grad[index] = (f_plus - f_minus) / (2 * h)
    return grad


def relative_error(a, b):
    """Relative distance ||a - b|| / (||a|| + ||b||), between 0 and 1."""
    denominator = np.linalg.norm(a) + np.linalg.norm(b)
    if denominator == 0.0:
        return 0.0
    return np.linalg.norm(a - b) / denominator


def gradient_check(f, tensors, h=1e-5):
    """Compare backward() with central differences for each tensor in `tensors`.

    Returns the list of relative errors, one per tensor. In double precision
    a correct gradient gives errors around 1e-8 or below.
    """
    for t in tensors:
        t.zero_grad()
    f().backward()
    analytic = [t.grad.copy() for t in tensors]

    errors = []
    for t, grad in zip(tensors, analytic):
        numeric = numerical_gradient(f, t, h)
        errors.append(relative_error(grad, numeric))
    return errors
