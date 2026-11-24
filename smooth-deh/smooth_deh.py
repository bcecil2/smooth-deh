import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import numpy as np
import torch
import pymanopt

from pymanopt.manifolds import Euclidean, Stiefel, SpecialOrthogonalGroup, Product
from scipy.spatial.distance import directed_hausdorff
from scipy.linalg import expm
from samplers import sample_skew, sample_ball



def deh(A,B):
    ab = directed_hausdorff(A,B)[0]
    ba = directed_hausdorff(B,A)[0]
    return max(ab,ba)

def approx_deh(A,B,alpha=20,beta=10,max_radius=None,x0=None,
               num_trial=10,skew_radius=5,translate_radius=0.1,tries=500,
               sample_translation=True):
    """Align two point clouds by minimizing a relaxation of the smooth Euclidean Hausdorff distance.

    Parameters
    ----------
    A, B : numpy.ndarray or torch.Tensor, shapes (m, d) and (n, d) must be of the same dimension.
    alpha : float, default=20
        Positive smoothing parameter for the outer soft maximum, larger alpha weights the maximums heavier,
        try changing this instead of beta.
    beta : float, default=10
        Positive smoothing parameter for the inner soft minima.
    max_radius : float or None, default=None
        Maximum trust-region radius (Delta_bar) for the RTR method, defaults to the diameter of SO(n)
    x0 : tuple of array-like or None, default=None
        Initial guess (Q, t), with shapes (d, d) and (d,). Q must be a rotation
        matrix. None lets Pymanopt choose a random initial point.
    num_trial : int, default=10
        Maximum number of search-and-restart rounds after the initial solve.
        Zero performs only the initial solve.
    skew_radius : float, default=5
        Radius of the sampling ball in the tangent space. 
        Orthogonal perturbations are generated using the exponential map.
    translate_radius : float, default=0.1
        Euclidean radius for sampled translation perturbations.
        Note that this is typically much smaller.
    tries : int, default=500
        Maximum number of perturbations evaluated.
        Restarts optimization at the first improving candidate; stop if none is found.
    sample_translation : bool, default=True
        Whether or not to perturb translations, in low dimensions it seems
        setting this to false can lead to better convergence behavior.

    Returns
    -------
    result : pymanopt.optimizers.optimizer.OptimizerResult
        Final optimizer result. ``result.point`` contains (Q, t), and
        ``result.cost`` is the smooth objective value
    cost : pymanopt.autodiff.Function
        Smooth objective callable as ``cost(Q, t)`` for the supplied clouds.
    """
    A = torch.as_tensor(A, dtype=torch.float64, device='cpu').detach()
    B = torch.as_tensor(B, dtype=torch.float64, device='cpu').detach()
    if x0 is not None:
        x0 = tuple(torch.as_tensor(x, dtype=torch.float64, device='cpu')
                   .detach().numpy() for x in x0)
    assert A.shape[1] == B.shape[1]
    D = A.shape[1]

    # need polar retraction (2nd order) here for convergence results
    M = Product([SpecialOrthogonalGroup(D,retraction='polar'), Euclidean(D)])
    def create_cost(A,B,alpha=alpha,beta=beta): 
        @pymanopt.function.pytorch(M)
        def smooth_deh(Q,t):
            moved = A@Q + t[None,:]
        
            D = moved[:, None, :] - B[None, :, :]
            # we use the squared difference here to avoid
            # diff problems at zero
            D = torch.sum(D**2, axis=-1)
        
            # Soft minimum over each row and column
            us = -torch.logsumexp(-beta * D, axis=1) / beta
            vs = -torch.logsumexp(-beta * D, axis=0) / beta
        
            # Soft maximum over both sets
            return torch.logsumexp(alpha * torch.concatenate([us, vs]), dim=(0)) / alpha
        return smooth_deh

    cost = create_cost(A,B)

    problem = pymanopt.Problem(M,cost)
    optimizer = pymanopt.optimizers.TrustRegions(verbosity=0)
    
    run_kwargs = {"initial_point": x0}
    run_kwargs["Delta_bar"] = max_radius

    result = optimizer.run(problem, **run_kwargs)
    for _ in range(num_trial):
        Q,t = result.point
        new_Q, new_t = local_min_search(
                       Q,t,result.cost,cost,skew_radius=skew_radius,
                         translate_radius=translate_radius,tries=tries,
                         sample_translation=sample_translation)
        # if none of our searches worked we should quit
        if new_Q is None:
            break

        
        run_kwargs["initial_point"] = (new_Q,new_t)
        candidate = optimizer.run(problem, **run_kwargs)
        result = candidate

    return result,cost


def local_min_search(Q,t,best,cost,skew_radius,translate_radius,tries,
                     sample_translation):
    '''Return the first improving sampled pair, or (None, None).

    Each attempt independently samples one skew perturbation and one
    translation perturbation, then evaluates their paired candidate.
    Set sample_translation=False to keep t fixed and ignore translate_radius.
    '''
    d = Q.shape[0]
    for trial in range(tries):
        s = sample_skew(d,skew_radius)
        pt = (t + sample_ball(d,translate_radius)
              if sample_translation else t)
        orth = Q@expm(s)
        c = cost(orth,pt)
        if c < best:
            return orth,pt
    return None,None
