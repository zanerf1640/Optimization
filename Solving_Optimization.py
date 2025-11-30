import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import math
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from goldmin_print import goldmin_print

# Define x varaible
x = sp.symbols('x')

# Define function
def func():
    return 4*x - 1.8*x**2 + 1.2*x**3 - 0.3*x**4

f_num = sp.lambdify(x, func(), 'numpy')

x_vals = np.linspace(-2, 4, 400)

y_vals = f_num(x_vals)

# Plot the Function
plt.figure(figsize=(10, 6))
plt.plot(x_vals, y_vals, label='f(x)', linewidth=2)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Plot of f(x) Function')
plt.grid(True)
plt.savefig('Function_Plot.png')
plt.show()

# Golden-Section Search
xopt, yopt, ea, i = goldmin_print(f_num, -2, 4, 0.01)
# Parabolic interpolation
print("\nGolden-Section Search Results")
print(f"xopt = {xopt:.5f}, f(xopt) = {yopt:.5f}, approximate error = {ea:.4f}%")
print("\n")




# Challenge 1 Implement Golden-Section Search for maximum of a function

# Golde-Section Search to find the Max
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



# Challenge 2: Use Golden-Section Search to find a minimum in the function
def goldmin_new(f, xl, xu, es=1e-3, verbose=True):
    """
    Golden-section search to find the MINIMUM of a unimodal function.
    Automatically determines the number of iterations needed to reach the tolerance.

    Parameters:
        f (function): Function to minimize
        xl, xu (float): Lower and upper bounds
        es (float): Desired tolerance (default 1e-3)
        verbose (bool): Print iteration details

    Returns:
        (x_opt, f_opt, n): Optimal x, f(x), and number of iterations used
    """
    phi = (1 + np.sqrt(5)) / 2

    #Compute iterations
    n = math.ceil(math.log(es / abs(xu - xl)) / math.log(1 - 1/phi))
    if verbose:
        print(f"Estimated iterations to reach es={es}: {n}")
    
    d = (phi - 1) * (xu - xl)
    x1 = xl + d
    x2 = xu - d
    f1 = f(x1)
    f2 = f(x2)

    for i in range(n):
        if f1 < f2:
            xu = x1
            x1 = x2
            f1 = f2
            d = (phi - 1) * (xu - xl)
            x2 = xu - d
            f2 = f(x2)
        else:
            xl = x2
            x2 = x1
            f2 = f1
            d = (phi - 1) * (xu - xl)
            x1 = xl + d
            f1 = f(x1)

        if verbose:
            print(f"Iterations: {i+1:2d}: xl={xl:.5f}, xu={xu:.5f}, x1={x1:.5f}, x2={x2:.5f}")
    
    if f1 < f2:
        x_opt1, f_opt1 = x1, f1
    else:
        x_opt1, f_opt1 = x2, f2
    
    return x_opt1, f_opt1, n

def func1(x):
    return ((x**2) / 2) - (2 * math.sin(x))

x_opt1, f_opt1, n = goldmin_new(func1, xl=0, xu=4, es=1e-3)
print(f"\nMinimum found at x = {x_opt:.6f}, f(x) = {f_opt:.6f}, using {n} iterations")
print("\n")



# Challenge 3: The Rosenbrock function testing the steepest descent

# Rosenbrock function
def Rf(X):
    x1, x2 = X
    return 100*(x2 - x1**2)**2 + (1 - x1)**2

# Gradient of Rosenbrock
def grad_f(X):
    x1, x2 = X
    dfdx1 = -400*x1*(x2 - x1**2) - 2*(1 - x1)
    dfdx2 = 200*(x2 - x1**2)
    return np.array([dfdx1, dfdx2])

def steepest_descent(f, grad_f, x0, alpha=0.002, tol=1e-6, max_iter=10000, verbose=True):
    x = np.array(x0, dtype=float)
    path = [x.copy()]

    for i in range(max_iter):
        g = grad_f(x)
        x_new = x - alpha * g

        if np.linalg.norm(x_new - x) < tol:
            if verbose:
                print(f"Converged after {i+1} iterations.")
            break

        x = x_new
        path.append(x.copy())

    return np.array(path), f(x)

# Run steepest descent
x0 = [-1.2, 1.0]
path, fmin_val = steepest_descent(Rf, grad_f, x0, alpha=0.001)

print(f"Final point: {path[-1]}")
print(f"Function minimum: {fmin_val}")

res = minimize(Rf, x0, method='BFGS', jac=grad_f)
print("\nSciPy BFGS result:")
print(f"x = {res.x}, f(x) = {res.fun}, iterations = {res.nit}")

# Plot the Rosenbrook Function and Descent Path
xr_vals = np.linspace(-2, 2, 400)
yr_vals = np.linspace(-1, 3, 400)
X, Y = np.meshgrid(xr_vals, yr_vals)
Z = 100*(Y-X**2)**2 + (1-X)**2

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
ax.plot(path[:,0], path[:,1], [Rf(p) for p in path], 'r.-', label='Steepest Descent Path', lw=2)
ax.set_title('Steepest Descent on Rosenbrock Function')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('f(x, y)')
ax.legend()
plt.savefig("Rosenbrook_3D_plot.png")
plt.show()

# 2D contour with path
plt.figure(figsize=(8, 6))
plt.contour(X, Y, Z, levels=np.logspace(-1, 3, 30), cmap='viridis')
plt.plot(path[:,0], path[:,1], 'r.-', label='Descent Path')
plt.scatter(1, 1, c='blue', marker='*', s=100, label='Minimum (1,1)')
plt.title("Steepest Descent Path on Rosenbrock Contour")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.savefig("Rosenbrook_Contour_plot.png")
plt.show()