import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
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