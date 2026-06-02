# import all necessary modules
import numpy as np
import matplotlib.pyplot as plt


# function (as a function)
def fx(x):
  return 3*x**2 - 3*x + 4

# derivative function
def deriv(x):
  return 6*x - 3

# plot the function and its derivative

# define a range for x
x = np.linspace(-2,2,2001)

# # plotting
# plt.plot(x,fx(x), x,deriv(x))
# plt.xlim(x[[0,-1]])
# plt.grid()
# plt.xlabel('x')
# plt.ylabel('f(x)')
# plt.legend(['y','dy'])
# plt.show()

# random starting point
localmin = np.random.choice(x,1)

# learning parameters
# learning_rate = .01
# training_epochs = 350
# run through training
# for i in range(training_epochs):
#   grad = deriv(localmin)
#   localmin = localmin - learning_rate*grad


# Store the model parameters and outputs on each iteration

# random starting point
# localmin = np.random.choice(x,1)

# learning parameters
learning_rate = .01
training_epochs = 168
# print(localmin, end = '1 \n')
# print(deriv(localmin), end = '2 \n')

# run through training and store all the results
modelparams = np.zeros((training_epochs,2))
for i in range(training_epochs):
  grad = deriv(localmin)
  localmin = localmin + learning_rate*grad
  modelparams[i,0] = localmin[0]
  modelparams[i,1] = grad[0]

print( fx(0.5) )
fig,ax = plt.subplots(1,2,figsize=(12,4))

for i in range(2):
  ax[i].plot(modelparams[:,i],'o-')
  ax[i].set_xlabel('Iteration')
  ax[i].set_title(f'Final estimated minimum: {localmin[0]:.5f}')

ax[0].set_ylabel('Local minimum')
ax[1].set_ylabel('Derivative')
print(localmin, end = '3\n')

plt.show()