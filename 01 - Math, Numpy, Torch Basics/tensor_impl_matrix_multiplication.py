import numpy as np 
import torch 


a = np.random.randn(4,1)
b = np.random.randn(1,2)
# print(a)
# print(np.round(np.dot(a, b), 1), '-------')
# print(np.round(a*b, 1), '-------')
# print(sum(a*b), '--------')
# print(np.round((a@b), 1))

matrix1 = torch.randn(5,4)
matrix2 = torch.randn(4,2)
matrix3 = np.array(matrix2)
matrix4 = torch.tensor(matrix3, dtype = torch.float)

print(np.round(np.array(matrix1@matrix2), 1), "OLD\n")
# print(np.round(np.array(matrix1@matrix3), 1))
print(matrix1@matrix4, 1)  

