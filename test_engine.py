"""Tests of the Tensor operations: forward values and gradients."""

import numpy as np
import pytest

from Autograd.engine import Tensor, unbroadcast
from Autograd.gradcheck import gradient_check

TOL = 1e-6


def random_tensor(shape, seed, low=-1.0, high=1.0):
    rng = np.random.default_rng(seed)
    return Tensor(rng.uniform(low, high, size=shape))


def assert_gradients_match(f, tensors):
    errors = gradient_check(f, tensors)
    for error in errors:
        assert error < TOL


# ---------- forward pass ----------

def test_forward_matches_numpy():
    a = random_tensor((3, 4), seed=0)
    b = random_tensor((3, 4), seed=1)
    w = random_tensor((4, 2), seed=2)

    assert np.allclose((a + b).data, a.data + b.data)
    assert np.allclose((a - b).data, a.data - b.data)
    assert np.allclose((a * b).data, a.data * b.data)
    assert np.allclose((a @ w).data, a.data @ w.data)
    assert np.allclose(a.exp().data, np.exp(a.data))
    assert np.allclose(a.relu().data, np.maximum(a.data, 0.0))
    assert np.allclose(a.sum(axis=0).data, a.data.sum(axis=0))
    assert np.allclose(a.mean().data, a.data.mean())


# ---------- unbroadcast ----------

def test_unbroadcast_sums_over_broadcast_axes():
    grad = np.ones((5, 3))
    assert unbroadcast(grad, (1, 3)).shape == (1, 3)
    assert np.allclose(unbroadcast(grad, (1, 3)), 5.0)
    assert np.allclose(unbroadcast(grad, (5, 1)), 3.0)
    assert np.allclose(unbroadcast(grad, (5, 3)), grad)


# ---------- gradients against closed forms ----------

def test_gradient_of_square_is_twice_x():
    # Using x twice checks that gradients accumulate: d(sum x^2)/dx = 2x.
    x = random_tensor((3, 3), seed=0)
    (x * x).sum().backward()
    assert np.allclose(x.grad, 2 * x.data)


def test_gradient_of_matmul():
    # For L = sum(A B), dL/dA = 1 B^T and dL/dB = A^T 1.
    a = random_tensor((3, 4), seed=0)
    b = random_tensor((4, 2), seed=1)
    (a @ b).sum().backward()
    ones = np.ones((3, 2))
    assert np.allclose(a.grad, ones @ b.data.T)
    assert np.allclose(b.grad, a.data.T @ ones)


def test_gradient_of_broadcast_bias():
    # A bias of shape (1, d) added to n rows receives a gradient of n.
    x = random_tensor((5, 3), seed=0)
    b = random_tensor((1, 3), seed=1)
    (x + b).sum().backward()
    assert b.grad.shape == (1, 3)
    assert np.allclose(b.grad, 5.0)


# ---------- gradients against central differences ----------

def test_gradcheck_add():
    a = random_tensor((3, 4), seed=0)
    b = random_tensor((3, 4), seed=1)
    c = random_tensor((3, 4), seed=2)
    assert_gradients_match(lambda: ((a + b) * c).sum(), [a, b])


@pytest.mark.parametrize("shape_b", [(1, 4), (3, 1), (1, 1)])
def test_gradcheck_add_broadcast(shape_b):
    a = random_tensor((3, 4), seed=0)
    b = random_tensor(shape_b, seed=1)
    c = random_tensor((3, 4), seed=2)
    assert_gradients_match(lambda: ((a + b) * c).sum(), [a, b])


@pytest.mark.parametrize("shape_b", [(3, 4), (1, 4), (3, 1)])
def test_gradcheck_mul(shape_b):
    a = random_tensor((3, 4), seed=0)
    b = random_tensor(shape_b, seed=1)
    c = random_tensor((3, 4), seed=2)
    assert_gradients_match(lambda: ((a * b) * c).sum(), [a, b])


def test_gradcheck_sub_and_neg():
    a = random_tensor((3, 4), seed=0)
    b = random_tensor((3, 4), seed=1)
    c = random_tensor((3, 4), seed=2)
    assert_gradients_match(lambda: ((a - b) * c).sum(), [a, b])
    assert_gradients_match(lambda: ((-a) * c).sum(), [a])


def test_gradcheck_matmul():
    a = random_tensor((3, 4), seed=0)
    b = random_tensor((4, 2), seed=1)
    c = random_tensor((3, 2), seed=2)
    assert_gradients_match(lambda: ((a @ b) * c).sum(), [a, b])


def test_gradcheck_exp():
    a = random_tensor((3, 4), seed=0)
    c = random_tensor((3, 4), seed=1)
    assert_gradients_match(lambda: (a.exp() * c).sum(), [a])


def test_gradcheck_log():
    # log needs positive inputs.
    a = random_tensor((3, 4), seed=0, low=0.5, high=2.0)
    c = random_tensor((3, 4), seed=1)
    assert_gradients_match(lambda: (a.log() * c).sum(), [a])


def test_gradcheck_relu():
    # Keep the inputs away from 0, where ReLU has no derivative.
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], size=(3, 4))
    a = Tensor(signs * rng.uniform(0.1, 1.0, size=(3, 4)))
    c = random_tensor((3, 4), seed=1)
    assert_gradients_match(lambda: (a.relu() * c).sum(), [a])


@pytest.mark.parametrize("axis, keepdims", [(None, False), (0, False), (1, False), (0, True), (1, True)])
def test_gradcheck_sum(axis, keepdims):
    a = random_tensor((3, 4), seed=0)
    out_shape = a.data.sum(axis=axis, keepdims=keepdims).shape
    c = random_tensor(out_shape, seed=1)
    assert_gradients_match(lambda: (a.sum(axis=axis, keepdims=keepdims) * c).sum(), [a])


def test_gradcheck_mean():
    a = random_tensor((3, 4), seed=0)
    c = random_tensor((3, 4), seed=1)
    assert_gradients_match(lambda: (a * c).mean(), [a])


def test_gradcheck_composite_expression():
    # A small network written by hand: log(sum(exp(relu(x W + b)))).
    x = random_tensor((5, 3), seed=0)
    w = random_tensor((3, 4), seed=1)
    b = random_tensor((1, 4), seed=2)
    assert_gradients_match(lambda: (x @ w + b).relu().exp().sum().log(), [x, w, b])


# ---------- the check itself ----------

def test_gradient_check_detects_a_wrong_gradient():
    # Replace the derivative rule of exp by a wrong one (2 exp instead of exp).
    a = random_tensor((2, 3), seed=0)

    def f():
        out = a.exp()

        def wrong_backward():
            a.grad += 2 * out.data * out.grad

        out._backward = wrong_backward
        return out.sum()

    errors = gradient_check(f, [a])
    assert errors[0] > 0.1
