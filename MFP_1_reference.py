import matplotlib.pyplot as plt
from mpmath import mp, airyai, airybi
import numpy as np

mp.dps = 50


def arrayize(arr, fn):
    return np.array([fn(x) for x in arr], dtype=float)


x_sections = [
    np.linspace(-40, -20, 201),
    np.linspace(-20, 8, 201),
    np.linspace(8, 15, 201)
]


color_ai = "#ff0000ff" 
color_bi = "#0015ff"   

plt.figure(figsize=(10, 6))


for x in x_sections:
    plt.plot(x, arrayize(x, airyai), color=color_ai, linewidth=2, label=None)
    plt.plot(x, arrayize(x, airybi), color=color_bi, linestyle="--", linewidth=2, label=None)

plt.plot([], [], color=color_ai, linewidth=2, label=r"$Ai(x)$")
plt.plot([], [], color=color_bi, linestyle="--", linewidth=2, label=r"$Bi(x)$")


plt.axhline(0, color="#424242", linestyle="--", linewidth=1)
plt.axvline(0, color="#424242", linestyle="--", linewidth=1)
plt.title("Airyjevi funkciji", fontsize=16)
plt.xlabel("x", fontsize=14)
plt.ylabel(r"$f(x)$", fontsize=14)
plt.xlim(-15, 5)
plt.ylim(-0.7, 0.7)
plt.grid(True, linestyle=":", linewidth=0.5)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()
