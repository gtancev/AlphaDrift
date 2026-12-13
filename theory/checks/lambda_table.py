"""Critical noncentrality lambda*(m, nu, alpha) for the ellipsoidal detector (Cor. on time to failure, Table 1)."""
from scipy.stats import chi2, ncx2
from scipy.optimize import brentq

def lam_star(m, nu, alpha):
    q = chi2.ppf(1 - nu, m)
    return brentq(lambda L: ncx2.sf(q, m, L) - alpha, 1e-9, 1e4)

if __name__ == "__main__":
    nu, alpha = 0.05, 0.5
    print("m  lambda*  sqrt(lambda*)  lambda*/m")
    for m in [1, 2, 3, 5, 10, 20, 50]:
        l = lam_star(m, nu, alpha)
        print(f"{m:<3}{l:8.2f}{l**0.5:14.2f}{l/m:11.2f}")
