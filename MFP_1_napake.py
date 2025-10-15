import matplotlib.pyplot as plt
from mpmath import mp, mpf, fac, rf, gamma, sin, cos, sqrt, exp, pi, airyai, airybi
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

x_lin1 = np.linspace(-40, 25, 500)


a = 0.355028053887817239
b = 0.258819403792806798

#Absolutna napaka
#plt.plot(x_lin1,np.abs(arrayize(x_lin1, airyai) - arrayize(x_lin1, Ai_neg, 3)),color="#540D6E",linewidth=2,label="Asimptotska vrsta za negativne x")
#plt.plot(x_lin1,np.abs(arrayize(x_lin1, airyai) - Ai_tay(x_lin1, a, b, 1000)),color="#EE4266",linewidth=2,label='Maclaurinova vrsta')
#plt.plot( x_lin1,np.abs(arrayize(x_lin1, airyai) - arrayize(x_lin1, Ai_pos, 30)),color="#FFD23F",linewidth=2,label='Asimptotska vrsta za pozitivne x')

#plt.plot(x_lin1,np.abs(arrayize(x_lin1, airybi) - arrayize(x_lin1, Bi_neg, 3)),color="#540D6E",linewidth=2,label="Asimptotska vrsta za negativne x")
#plt.plot(x_lin1,np.abs(arrayize(x_lin1, airybi) - Bi_tay(x_lin1, a, b, 1000)),color="#EE4266",linewidth=2,label='Maclaurinova vrsta')
#plt.plot( x_lin1,np.abs(arrayize(x_lin1, airybi) - arrayize(x_lin1, Bi_pos, 30)),color="#FFD23F",linewidth=2,label='Asimptotska vrsta za pozitivne x')

#plt.title("Absolutna napaka Bi", fontsize=16)
#plt.xlabel("x", fontsize=14)
#plt.ylabel('Absolutna napaka', fontsize=14)
#plt.axhline(y=1e-10,color="#000000",linestyle="--",linewidth=1.2,label=r"$10^{-10}$")
#plt.yscale("log")
#plt.grid(True, which="both", linestyle=":", linewidth=0.6)
#plt.legend(fontsize=12)
#plt.tight_layout()
#plt.show()

#realtivna napaka

x_lin1 = np.linspace(-30, -20, 201)
x_lin2 = np.linspace(-20, 4.5, 201)  
x_lin3 = np.linspace(4.5, 15, 201)


err_neg = np.abs(arrayize(x_lin1, airyai) - arrayize(x_lin1, Ai_neg, 30)) / np.abs(arrayize(x_lin1, airyai))
err_tay = np.abs(arrayize(x_lin2, airyai) - Ai_tay_rec(x_lin2, a, b, 1000)) / np.abs(arrayize(x_lin2, airyai))
err_pos = np.abs(arrayize(x_lin3, airyai) - arrayize(x_lin3, Ai_pos, 4)) / np.abs(arrayize(x_lin3, airyai))

err_neg = np.abs((arrayize(x_lin1, airybi) - arrayize(x_lin1, Bi_neg, 3)) / arrayize(x_lin1, airybi))
err_tay = np.abs((arrayize(x_lin2, airybi) - Bi_tay_rec(x_lin2, a, b, 1000))) / arrayize(x_lin2, airybi)
err_pos = np.abs((arrayize(x_lin3, airybi) - arrayize(x_lin3, Bi_pos, 300))) / arrayize(x_lin3, airybi)

plt.figure(figsize=(10, 6))
plt.plot(x_lin1, err_neg, marker='o', markersize=4, linestyle='None', color="#1b9e77", label="Asimptotska vrsta za negativne x")
plt.plot(x_lin2, err_tay, marker='o', markersize=4, linestyle='None', color="#7570b3", label="Maclaurinova vrsta")
plt.plot(x_lin3, err_pos, marker='o', markersize=4, linestyle='None', color="#66a61e", label="Asimptotska vrsta za negativne x")
plt.axhline(y=1e-10,color="#000000",linestyle="--",linewidth=1.2,label=r"$10^{-10}$")
plt.yscale("log")
plt.title("Relativna napaka Bi", fontsize=16)
plt.xlabel("x", fontsize=14)
plt.ylabel("Relativna napaka", fontsize=14)
plt.grid(True, which="both", linestyle=":", linewidth=0.5)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()









