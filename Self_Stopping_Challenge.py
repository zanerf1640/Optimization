import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from goldmin import goldmin

# Define X 
x = sp.symbols('x')

# Define the function
def func():
    return 4*x - 1.8*x**2 + 1.2*x**3 - 0.3*x**4

f_num = sp.lambdify(x, func(), 'numpy')

x_min, f_min, ea, iter = goldmin(f=f_num, xl=-2, xu=4)

print(f"\nFinal Results:")
print(f"Minimum at x = {x_min:.5f}")
print(f"f(x_min) = {f_min:.5f}")
print(f"Iterations = {iter}\n")

#----Plot-----
x_vals = np.linspace(-2, 4, 400)
y_vals = f_num(x_vals)

plt.figure(figsize=(8, 5))
plt.plot(x_vals, y_vals, 'b-', label='f(x)')
plt.plot(x_min, f_min, 'ro', label=f'Minimum at x={x_min:.2f}')
plt.title('Self-Stopping Golden-Section Search (Minimization)')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.savefig("Self-Stopping_Challenge.png")
plt.show()