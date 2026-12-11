import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as G
def E1b(z,beta):
    """two-parameter Mittag-Leffler E_{1,beta}(z), real z, beta>1, via integral rep."""
    f=lambda t: np.exp(z*t)
    v,_=quad(f,0,1,weight='alg',wvar=(0,beta-2),limit=200)
    return v/G(beta-1)
def E1b_series(z,beta,K=200):
    k=np.arange(K); from scipy.special import gammaln
    s=0.0
    for kk in range(K):
        s+= z**kk/G(kk+beta)
    return s
