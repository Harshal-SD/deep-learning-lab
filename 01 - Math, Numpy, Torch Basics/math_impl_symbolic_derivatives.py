import numpy as np
import sympy as sym

x = sym.symbols('x')

fx = 2*x**2
gx = 4*x**3  - 3*x**4

df = sym.diff(fx)
dg = sym.diff(gx)

product = fx*dg + gx*df

product_viasympy = sym.diff(fx*gx)

print("f(x)")
print(fx)
print("g(x)")
print(gx)

print("The product calculated manually ")
print(product)
print("The product calculated using sympy")
print(product_viasympy)

