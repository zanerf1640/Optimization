import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Define x varaible
x = sp.symbols('x')

# Define Function
def func():
    return 4*x - 1.8*x**2 + 1.2*x**3 - 0.3*x**4

f_num = sp.lambdify(x, func(), 'numpy')

def goldmax(f, xl, xu, es=0.01, Ea=1.e-7, maxit=30, verbose = True):
    """
    Golden-section search to find the maximum of a unimodal function f on [xl, xu].
    
    Parameters:
        f (function): The function to maximize.
        a, b (float): Interval [a, b] containing the maximum.
        Ea (float): Stopping tolerance.
        maxit (int): Maximum number of iterations.

    Returns:
        x_max (float): Approximate location of the maximum.
        f_max (float): Function value at the maximum.
    """
    phi = (1 + np.sqrt(5)) / 2
    iter = 0
    d = (phi - 1) * (xu - xl)

    x1 = xl + d
    x2 = xu - d
    f1 = f(x1)
    f2 = f(x2)

    xopt = None
    fopt = None
    ea = 100.0

    while ea > es and iter < maxit:
        iter += 1

        if f1 > f2:
            xl = x2
            x2 = x1
            f2 = f1
            d = (phi - 1) * (xu - xl)
            x1 = xl + d
            f1 = f(x1)
        else:
            xu = x1
            x1 = x2
            f1 = f2
            d = (phi - 1) * (xu - xl)
            x2 = xu - d
            f2 = f(x2)
        
        if f1 > f2:
            xopt = x2 
            fopt = f1
        else:
            xopt = x2
            fopt = f2
        
        if xopt != 0:
            ea = (1-(1 / phi)) * abs((xu - xl) / xopt) * 100
        
        if verbose:
            print(f"Iter {iter:2d}: xopt={xopt:.5f}, fopt={fopt:.5f}, ea={ea:.4f}%")
    
    return xopt, fopt

x_opt, f_opt = goldmax(f=f_num, xl=-2, xu=4, es=1, maxit=30)
print(f"\nFinal Results: x = {x_opt:.5f}, f(x) = {f_opt:.5f}")
print("\n")

# --- PLOTTING SECTION ---
x_vals = np.linspace(-2, 4, 400)
y_vals = f_num(x_vals)

plt.figure(figsize=(8, 5))
plt.plot(x_vals, y_vals, 'b-', label='f(x)')
plt.plot(x_opt, f_opt, 'ro', label=f'Max at x={x_opt:.2f}')
plt.title('Golden-Section Search for Maximum')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.savefig("Goldmax_Plot.png")
plt.show()