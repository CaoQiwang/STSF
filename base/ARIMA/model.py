"""Independent ARIMA(1,1,1), no drift. CSS with conditional innovations, fixed training span."""
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize

def css(params, d):
    phi, theta = params
    e = lfilter([1., -phi], [1., theta], d)
    grads = -lfilter([1.], [1., theta], np.stack([d[:-1], e[:-1]]), axis=1)
    scale = max(d @ d, 1e-15)
    return (e @ e) / scale, 2 * (grads @ e[1:]) / scale

def fit(x):
    params = []
    for row in np.diff(x.astype('float64'), axis=0).T:
        if np.all(row == 0):
            params.append((0., 0.))
            continue
        opts = [minimize(css, p, args=(row.copy(),), method='L-BFGS-B', jac=True,
                         bounds=[(-.999,.999)]*2,options={'maxiter':120})
                for p in ((0.25,-0.6),(0.,0.))]
        best = min((o for o in opts if o.success and np.isfinite(o.fun)),key=lambda o:o.fun,default=None)
        if best is None:raise RuntimeError(f'No ARIMA convergence at node {len(params)}')
        params.append(best.x)
    return np.array(params)

def predict(x,params,h):
    # x [origin, L, N]; reset innovations per window. No filter state from preceding windows.
    phi,theta = params.T
    eps=np.zeros_like(x[:,0],dtype=np.float64)
    prev=np.zeros_like(eps)
    for i in range(1,x.shape[1]):
        delta=x[:,i].astype(np.float64)-x[:,i-1]
        eps=delta-phi*prev-theta*eps
        prev=delta
    first=phi*prev+theta*eps
    accum=np.cumsum(phi**np.arange(h)[:,None],axis=0)
    return (x[:, -1:, :]+first[:,None,:]*accum[None]).astype(np.float32)
