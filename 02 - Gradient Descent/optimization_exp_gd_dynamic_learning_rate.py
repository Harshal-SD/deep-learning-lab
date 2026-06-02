import numpy as np 
import matplotlib.pyplot as plt

def function(x):
    return 3*x**2 - 3*x + 4

def deriv(x):
    return 6*x - 3

x = np.linspace(-2, 2, 2001)
localmin = np.random.choice(x, 1)
startvalue = localmin[:]
learning_rate = 0.101
traning_epoch = 50
modelparamsTime = np.zeros((traning_epoch,3))

# using time based gradient 


# run through training and store all the results
for i in range(traning_epoch):
  grad = deriv(localmin)
  lr = learning_rate*(1-(i+1)/traning_epoch)
  localmin = localmin - lr*grad
  modelparamsTime[i,0] = localmin[0]
  modelparamsTime[i,1] = grad[0]
  modelparamsTime[i,2] = lr

print(startvalue)
print(deriv(localmin))
print(localmin)
print(function(0.5))
print(np.mean(modelparamsTime))


# fig,ax = plt.subplots(1,3,figsize=(10,3))

# # generate the plots
# for i in range(3):
#   ax[i].plot(modelparamsTime[:,i],'o-',markerfacecolor='w')
#   ax[i].set_xlabel('Iteration')
# ax[0].set_ylabel('Local minimum')
# ax[1].set_ylabel('Derivative')
# ax[2].set_ylabel('Learning rate')
# ax[2].legend(['Fixed l.r.','Grad-based l.r.','Time-based l.r.'])

# plt.tight_layout()
# plt.show()
# fig,ax = plt.subplots(1,3,figsize=(10,3))

# # generate the plots
# for i in range(3):
#   ax[i].plot(modelparamsTime[:,i],'o-',markerfacecolor='w')
#   ax[i].set_xlabel('Iteration')

# ax[0].set_ylabel('Local minimum')
# ax[1].set_ylabel('Derivative')
# ax[2].set_ylabel('Learning rate')
# ax[2].legend(['Fixed l.r.','Grad-based l.r.','Time-based l.r.'])

# plt.tight_layout()
# plt.show()