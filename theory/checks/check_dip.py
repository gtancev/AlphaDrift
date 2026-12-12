"""Monte Carlo check of the first-order alarm-rate dip under uniform gain loss (Theorem: initial dip)."""
import numpy as np
from scipy.stats import chi2
rng=np.random.default_rng(0)
m=n=3; nu=0.05; q=chi2.ppf(1-nu,m)
S=np.array([[0.5,0,0],[0,-0.4,0],[0,-0.5,-0.5]]); Sx=np.diag([237.,7.5,11.5])**2; Sx[1,2]=Sx[2,1]=0.3*7.5*11.5
mux=np.array([263.,10.9,22.1]); sig=2.0
Sig=S@Sx@S.T+sig**2*np.eye(m); Si=np.linalg.inv(Sig)
K=np.trace(Si@S@Sx@S.T)
pred=lambda e: nu-2*q*chi2.pdf(q,m)*K/m*e
N=4_000_000
for e in [0.0,0.01,0.03]:
    St=(1-e)*S; mu=S@mux; mut=St@mux; Ct=St@Sx@St.T+sig**2*np.eye(m)
    L=np.linalg.cholesky(Ct); y=mut+rng.standard_normal((N,m))@L.T-mu
    far=np.mean(np.einsum('ij,jk,ik->i',y,Si,y)>q)
    print(f"eps={e}: MC FAR={far:.4f}  first-order={pred(e):.4f}")
