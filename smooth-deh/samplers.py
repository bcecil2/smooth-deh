import numpy as np


def sample_skew(d,r):
    '''
        sample a skew symmetric matrix within
        the ball centered at 0 of radius r under the frobenius norm
    '''
    m = d * (d - 1) // 2
    radius = r * np.random.rand()**(1/m)

    X = np.random.normal(size=(d,d))
    S = X - X.T
    S /= np.linalg.norm(S,axis=(0,1),keepdims=True)

    S *= radius
    return S


def sample_ball(d, r):
    '''
        sample one point from the ball centered at 0 of radius r in d dimensions
    '''
    X = np.random.randn(d)
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    radius = r * np.random.rand()**(1/d)

    return X * radius
