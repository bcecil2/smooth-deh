This repository contains the paper and code for *Computing the Euclidean Hausdorff Distance via Log-Sum-Exp Smoothing Approximation*

To run our code clone this repository and then

```
cd smooth-deh
pip install .
```

The experiments in the paper are in the accompanying notebooks, to use `smooth_deh.py` we provide `example.py` which contains the following starter code
```python
from smooth_deh import approx_deh, deh
import numpy as np
import torch 

# set seeds for optimization
np.random.seed(0)
torch.manual_seed(0)

A = np.random.randn(10,3)
B = np.random.randn(10,3)

# returns the resulting optimizer and the smooth cost function for analysis
result, cost = approx_deh(A,B)
Q, t = result.point
smooth_cost = result.cost
print(f'smooth objective cost: {smooth_cost: .3f}')
print(f'Nonsmooth objective cost: {deh(A@ Q + t, B): .3f}')
```
