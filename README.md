# Autograd from scratch

A small reverse-mode automatic differentiation engine written with NumPy.
It follows the idea of Andrej Karpathy's micrograd.
The difference is that it works on arrays instead of single numbers.
On top of the engine, the repository builds a multilayer perceptron, two losses and an optimizer.

## What it does

Each operation on a `Tensor` records its inputs and the rule for its derivative.
Calling `backward()` on the result walks this graph from the end to the start.
It fills the `grad` of every tensor that took part in the computation.

The engine supports:

- addition, subtraction, negation and element-wise product, with broadcasting;
- matrix product of 2-D tensors;
- `exp`, `log` and `relu`;
- `sum` over all entries or over one axis, and `mean`.

The `nn` module adds:

- `Linear` and `MLP` layers;
- `mse_loss` and `cross_entropy` (computed with the max shift, so it stays finite for large scores);
- the `SGD` optimizer.

## Repository structure

```
autograd/
    engine.py      Tensor class and backward pass
    nn.py          layers, losses and optimizer
    gradcheck.py   numerical check of the gradients
tests/
    test_engine.py tests of each operation
    test_nn.py     tests of the layers, losses and training
examples/
    check_gradients.py  prints the gradient check error of each operation
```

## Installation

```
pip install -r requirements.txt
```

## Example

```python
import numpy as np
from autograd.engine import Tensor
from autograd.nn import MLP, SGD, cross_entropy

rng = np.random.default_rng(0)
x = Tensor(rng.normal(size=(100, 2)))
y = (x.data[:, 0] * x.data[:, 1] > 0).astype(int)

model = MLP([2, 16, 16, 2], rng=rng)
optimizer = SGD(model.parameters(), lr=0.1)

for step in range(200):
    optimizer.zero_grad()
    loss = cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
```

## Gradient check

The gradients from `backward()` are compared with a numerical estimate.
Each partial derivative is approximated by the central difference:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + h e_i) - f(x - h e_i)}{2h}$$

Here $e_i$ is the vector with a 1 in position $i$ and 0 elsewhere.
The error of this formula is of order $h^2$.
The default step is $h = 10^{-5}$.

The two gradients are compared with the relative error:

$$\text{error} = \frac{\lVert g_{\text{backward}} - g_{\text{numerical}} \rVert}{\lVert g_{\text{backward}} \rVert + \lVert g_{\text{numerical}} \rVert}$$

A correct gradient gives an error far below $10^{-6}$.
A wrong derivative rule gives an error close to 1.

To run the check on every operation:

```
python -m examples.check_gradients
```

Output:

```
operation              max relative error
add                    9.44e-12
add (broadcast bias)   8.01e-12
mul                    8.73e-12
sub                    1.08e-11
matmul                 1.00e-11
exp                    8.48e-12
log                    2.97e-11
relu                   3.21e-12
sum (axis=1)           4.56e-12
mean                   8.74e-12
MLP + MSE              1.48e-10
MLP + cross-entropy    8.02e-10
```

ReLU has no derivative at 0.
The check is only meaningful when no input lies closer than $h$ to 0.
The tests choose inputs away from 0 for this reason.

## Tests

```
pytest
```

The tests check three things:

- the forward values match the same computation in NumPy;
- the gradients match known formulas, for example $\nabla_x \sum x^2 = 2x$ or $\nabla_z L = (\text{softmax}(z) - \text{one-hot}(y)) / n$ for the cross-entropy;
- the gradients match the central difference, for each operation and for a full MLP.

One test also replaces a derivative rule by a wrong one and checks that the gradient check catches it.

## Acknowledgements

A huge thanks to Paul Wassermann for his valuable advice.
He suggested adding unit tests, a gradient check and this README.
