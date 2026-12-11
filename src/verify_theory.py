import sys; sys.path.insert(0,'.')
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as G
from ml import E1b, E1b_series
rng=np.random.default_rng(0)
# 1) ML integral rep vs series
for beta in [1.3,1.7,2.0,2.5]:
    for z in [-0.5,-3.0]:
        print('ML check',beta,z,E1b(z,beta),E1b_series(z,beta))
# 2) closed form of anchor term: int_0^L (L-u)^{g-1} e^{-lam u} du /Gamma(g) == L^g E_{1,g+1}(-lam L)
for g in [0.3,0.7,1.0,1.6]:
    for L in [0.5,2.0]:
        for lam in [0.0,0.4,5.0]:
            num,_=quad(lambda u: np.exp(-lam*u),0,L,weight='alg',wvar=(0,g-1))
            num/=G(g)
            cf=L**g*(E1b(-lam*L,g+1) if lam>0 else 1/G(g+1))
            assert abs(num-cf)<1e-8*max(1,abs(cf)),(g,L,lam,num,cf)
print('closed form G_lambda OK')
# 3) full operator with psi(t)=t^2 (nonlinear generator), q deterministic test function
psi=lambda t:t**2; dpsi=lambda t:2*t
a=0.5
q=lambda t: 1.3+np.sin(3*t)
def C(tau,g,lam):
    f=lambda w:(q(w)-np.exp(-lam*(psi(w)-psi(a)))*q(a))*dpsi(w)
    v,_=quad(f,a,tau,weight='alg',wvar=(0,g-1)) if False else (None,None)
    # (psi(tau)-psi(w))^{g-1}: substitute
    v,_=quad(lambda w:(psi(tau)-psi(w))**(g-1)*(q(w)-np.exp(-lam*(psi(w)-psi(a)))*q(a))*dpsi(w),a,tau,limit=400,points=[tau])
    return v/G(g)
def RL(tau,g):
    v,_=quad(lambda w:(psi(tau)-psi(w))**(g-1)*q(w)*dpsi(w),a,tau,limit=400)
    return v/G(g)
for g in [0.7,1.5]:
  for lam in [0.3,3.0]:
    tau=1.4; L=psi(tau)-psi(a)
    lhs=C(tau,g,lam); rhs=RL(tau,g)-q(a)*L**g*E1b(-lam*L,g+1)
    print('factorised closed form psi=t^2',g,lam,lhs,rhs)
# 4) derivative: D^{psi,lam,theta} q = Caputo_psi q + lam q(a) L^{1-theta} E_{1,2-theta}(-lam L)
# compute D numerically: (1/psi') d/dtau I^{1-theta}(Delta q)
def I(tau,al,lam):
    return quad(lambda w:(psi(tau)-psi(w))**(al-1)*(q(w)-np.exp(-lam*(psi(w)-psi(a)))*q(a))*dpsi(w),a,tau,limit=400)[0]/G(al)
def Dnum(tau,th,lam,h=1e-5):
    return (I(tau+h,1-th,lam)-I(tau-h,1-th,lam))/(2*h)/dpsi(tau)
def Caputo(tau,th):
    dq=lambda w:3*np.cos(3*w)
    return quad(lambda w:(psi(tau)-psi(w))**(-th)*dq(w),a,tau,limit=400)[0]/G(1-th)
for th in [0.3,0.7]:
  for lam in [0.0,0.5,4.0]:
    tau=1.3; L=psi(tau)-psi(a)
    corr= lam*q(a)*L**(1-th)*E1b(-lam*L,2-th) if lam>0 else 0
    print('derivative',th,lam,Dnum(tau,th,lam), Caputo(tau,th)+corr, ' RL limit',Caputo(tau,th)+q(a)*L**(-th)/G(1-th))
# 5) rates: exact error e(L)=|q(a)| L^g E(-lam L); pointwise lam*e -> L^{g-1}/Gamma(g); uniform sup_L e ~ lam^{-min(g,1)}
for g in [0.5,0.7,1.0,1.5]:
    Ls=np.linspace(1e-4,1.0,400)
    out=[]
    for lam in [10,100,1000]:
        e=np.array([L**g*E1b(-lam*L,g+1) for L in Ls])
        out.append((lam,e.max(), lam*e[-1], 1/G(g)))
    print('rates g=',g,[(l,round(m,6),round(p,4)) for l,m,p,_ in out],'pointwise limit',1/G(g))
