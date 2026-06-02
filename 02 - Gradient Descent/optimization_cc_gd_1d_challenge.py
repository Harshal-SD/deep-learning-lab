# import all necessary modules
import numpy as np
import matplotlib.pyplot as plt


# function (as a function)
def fx(x):
  return np.cos(2*np.pi*x) + x**2

# derivative function
def deriv(x):
  # return -2*np.pi*np.sin(2*np.pi*x) + 2*x
  return -2 * np.pi * np.sin(2 * np.pi * x) + 2 * x

# plot the function and its derivative

# define a range for x
x = np.linspace(-2,2,2001)

# plotting
# plt.plot(x,fx(x), x,deriv(x))
# plt.xlim(x[[0,-1]])
# plt.grid()
# plt.xlabel('x')
# plt.ylabel('f(x)')
# plt.legend(['y','dy'])
# plt.show()

# random starting point
# localmin = np.random.choice(x,1)
localmin = np.array(0)
# learning parameters
learning_rate = .01
training_epochs = 100
# # run through training
for i in range(training_epochs):
  grad = deriv(localmin)
  localmin = localmin - learning_rate*grad

plt.plot(x,fx(x), x,deriv(x))
plt.plot(localmin,deriv(localmin),'ro') 
plt.plot(localmin,fx(localmin),'ro')

plt.xlim(x[[0,-1]])
plt.grid()
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend(['f(x)','df','f(x) min'])
plt.title('Empirical local minimum: %s'%localmin)
plt.show()
     
# Store the model parameters and outputs on each iteration

# # # # random starting point
# localmin = np.random.choice(x,1)

# # # learning parameters
# learning_rate = .01
# training_epochs = 100
# print(localmin, end = '1 \n')
# print(deriv(localmin), end = '2 \n')

# # run through training and store all the results
# modelparams = np.zeros((training_epochs,2))
# for i in range(training_epochs):
#   grad = deriv(localmin)
#   localmin = localmin - learning_rate*grad
#   modelparams[i,0] = localmin[0]
#   modelparams[i,1] = grad[0]

# fig,ax = plt.subplots(1,2,figsize=(12,4))

# for i in range(2):
#   ax[i].plot(modelparams[:,i],'o-')
#   ax[i].set_xlabel('Iteration')
#   ax[i].set_title(f'Final estimated minimum: {localmin[0]:.5f}')

# ax[0].set_ylabel('Local minimum')
# ax[1].set_ylabel('Derivative')
# print(localmin, end = '3\n')

# plt.show()