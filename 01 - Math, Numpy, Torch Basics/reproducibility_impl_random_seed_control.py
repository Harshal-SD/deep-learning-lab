import numpy as np
import torch

torch.manual_seed(14)
print( torch.randn(4) ) #output - tensor([-1.0141, -0.3720, -0.7516, -0.8623])

np.random.seed(17)
print( np.random.randn(4) ) #generic as well as most commonly used 

# seed1 = np.random.RandomState(17)
# print( seed1.randn(5) ) this is a class and we use instance of that 

np.random.seed(17)
print( np.random.randn(4) ) #generic as well as most commonly used

