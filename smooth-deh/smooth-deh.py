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

def min_fn_val(A,B,alpha,beta):
    ratio = -alpha/beta
    M = A.shape[0]
    N = B.shape[0]
    return (1/alpha)*np.log(M*N**ratio + N*M**ratio)
    
def approx_deh(A,B,alpha=20,beta=10,max_radius=None,x0=None,
               num_trial=10,skew_radius=5,translate_radius=0.1,tries=500,
               sample_translation=True):
    '''
    approximate dEH(A,B) by replacing max and min with LSE approximation
    and optimizing over rotations and translations.

    Uses Pymanopt's TrustRegions optimizer with verbosity=0.
    After the initial solve, attempt up to num_trial search-and-restart rounds.
    Each search evaluates up to tries paired perturbations using the supplied
    radii and sample_translation setting. Stop if no improvement is found.
    Set num_trial=0 to perform only the initial solve.
    '''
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
    min_relax_cost = min_fn_val(A,B,alpha,beta)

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

    return result,cost,min_relax_cost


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
