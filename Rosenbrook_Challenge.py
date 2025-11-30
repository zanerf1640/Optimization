import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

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