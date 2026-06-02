import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

z = [5,7,10]

# this one is my solution in my kerywords
# softmax = np.exp(z)
# sum = np.sum(softmax)     
# sigma = softmax/sum

# print(sigma)
# print(np.sum(sigma))

z = [5,7,10]
# this is how you are supposed to give names to variables for better understanding 
# compute the softmax result
# num = np.exp(z)
# den = np.sum( np.exp(z) )
# sigma = num / den

# print(sigma)
# print(np.sum(sigma))

# using pytorch 

softfunc = nn.Softmax(dim = 0)

sigma = softfunc( torch.tensor(z) )
print(sigma)

