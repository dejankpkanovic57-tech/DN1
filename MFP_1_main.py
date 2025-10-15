import matplotlib.pyplot as plt
from mpmath import mp, mpf, fac, rf, gamma, sin, cos, sqrt, exp, pi
import numpy as np

mp.dps = 50


def arrayize(arr, fn, *args):
    return np.array([fn(x, *args) for x in arr])

def xi(x):
    return mpf("2") / 3 * abs(x) ** mpf("1.5")

def u_s(s):
    return gamma(3*s + 0.5) / (54**s * fac(s) * gamma(s + 0.5))

#Taylorjev razvoj

def f_rec(x, n):
    x = mpf(x)
    c = rf(1/3, 0)
    term = c
    for k in range(1, n+1):
        term *= (1/3 + k - 1) * 3 * x**3 / ((3*k)*(3*k - 1)*(3*k - 2))
        c += term
    return c

def g_rec(x, n):
    x = mpf(x)
    c = rf(2/3, 0) * x / fac(1)
    term = c
    for k in range(1, n+1):
        term *= (2/3 + k - 1) * 3 * x**3 / ((3*k + 1)*(3*k)*(3*k - 1))
        c += term
    return c

def Ai_tay_rec(x, a, b, n):
    return a * arrayize(x, f_rec, n) - b * arrayize(x, g_rec, n)

def Bi_tay_rec(x, a, b, n):
    return np.sqrt(3) * (a * arrayize(x, f_rec, n) + b * arrayize(x, g_rec, n))

#Asimptotski razvoj

def asymptotic_sum(x, n, term_fn):
    x = mpf(x)
    c = mpf(0)
    prev = mpf("1e100")
    for s in range(n + 1):
        term = term_fn(x, s)
        c += term
        if abs(term) >= abs(prev):  # Konvergenca
            break
        prev = term
    return c

def P(x, n): return asymptotic_sum(x, n, lambda x, s: (-1)**s * u_s(2*s) / x**(2*s))
def Q(x, n): return asymptotic_sum(x, n, lambda x, s: (-1)**s * u_s(2*s + 1) / x**(2*s + 1))
def L(x, n): return asymptotic_sum(x, n, lambda x, s: u_s(s) / x**s)

def Ai_neg(x, n):
    x = mpf(x)
    z = xi(x)
    return 1/(sqrt(pi)*(-x)**(1/4)) * (sin(z - pi/4)*Q(z, n) + cos(z - pi/4)*P(z, n))

def Bi_neg(x, n):
    x = mpf(x)
    z = xi(x)
    return 1/(sqrt(pi)*(-x)**(1/4)) * (-sin(z - pi/4)*P(z, n) + cos(z - pi/4)*Q(z, n))

def Ai_pos(x, n):
    x = mpf(x)
    z = xi(x)
    return exp(-z) / (2 * sqrt(pi) * x**(1/4)) * L(-z, n)

def Bi_pos(x, n):
    x = mpf(x)
    z = xi(x)
    return exp(z) / (sqrt(pi) * x**(1/4)) * L(z, n)



a = mpf("0.355028053887817239")
b = mpf("0.258819403792806798")

x_neg = np.linspace(-40, -20, 201)
x_tay = np.linspace(-20, 8, 201)
x_pos = np.linspace(8, 15, 201)



plt.figure(figsize=(10, 6))

plt.plot(x_neg, arrayize(x_neg, Ai_neg, 5), color="#1b9e77", linewidth=2, label=r"$Ai_{\mathrm{neg}}(x)$")
plt.plot(x_neg, arrayize(x_neg, Bi_neg, 5), color="#d95f02", linewidth=2, label=r"$Bi_{\mathrm{neg}}(x)$")
plt.plot(x_tay, Ai_tay_rec(x_tay, a, b, 1000), color="#7570b3", linewidth=2, linestyle="--", label=r"$Ai_{\mathrm{tay}}(x)$")
plt.plot(x_tay, Bi_tay_rec(x_tay, a, b, 1000), color="#e7298a", linewidth=2, linestyle="--", label=r"$Bi_{\mathrm{tay}}(x)$")
plt.plot(x_pos, arrayize(x_pos, Ai_pos, 10), color="#66a61e", linewidth=2, label=r"$Ai_{\mathrm{pos}}(x)$")
plt.plot(x_pos, arrayize(x_pos, Bi_pos, 50), color="#e6ab02", linewidth=2, label=r"$Bi_{\mathrm{pos}}(x)$")


plt.title("Airyjevi funkciji izračunani z različnimi razvoji", fontsize=16)
plt.xlabel("x", fontsize=14)
plt.ylabel(r"$f(x)$", fontsize=14)
plt.axhline(y=0, color="#ADADAD", linestyle=":", linewidth=1)
plt.ylim(-0.7, 0.7)
plt.grid(True, which="both", linestyle=":", linewidth=0.5)
plt.legend(fontsize=12, loc="best")
plt.tight_layout()
plt.show()
