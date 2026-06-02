import numpy as np
import torch.nn


# prob = [0,4,7,8,5,1]

# min_index = np.argmin(prob)
# max_index = np.argmax(prob)

# print(f"Minimum index: {min_index} and maximum index: {max_index}")

matrix = np.array([[5,2,3], 
                  [94,-5,2]
                  ])

# min_index1 = np.argmin(matrix, axis = 0)
# min_index2 = np.argmin(matrix, axis = 1)


# print(f"Minimum index: {min_index1} and min index: {min_index2}")


matrix = torch.tensor(matrix)

min_colwise = torch.min(matrix, axis = 0)
min = torch.argmin(matrix)
print(f"the index of the lowest elemnt is: {min_colwise}")