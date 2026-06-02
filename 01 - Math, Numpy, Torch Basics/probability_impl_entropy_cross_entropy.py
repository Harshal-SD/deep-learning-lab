import numpy as np
import torch

p = [.25, .75]

H = 0
for i in p:
    H += -i*np.log(i)

print(f"The entropy is {H}")