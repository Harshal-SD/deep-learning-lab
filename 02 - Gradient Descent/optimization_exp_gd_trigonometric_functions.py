import numpy as np 
import matplotlib.pyplot as plt

x = np.linspace(-2*np.pi, 2*np.pi, 401)

def function(x):
    return np.sin(x) * np.exp(-x**2*.05)

def deriv(x):
    return np.cos(x)*np.exp(-x**2*.05) - np.sin(x)*.1*x*np.exp(-x**2*.05)


# localmin = np.random.choice(x, 1)
# startpoint = localmin 
# learning_rate = 0.1
# training_epoch = 500

# for i in range(training_epoch):
#     grad = deriv(localmin)
#     localmin = localmin - learning_rate*grad

# print(startpoint)
# print(localmin)
# plt.plot(x,function(x), x,deriv(x),'--')
# plt.plot(localmin,deriv(localmin),'ro')
# plt.plot(localmin,function(localmin),'ro')
# plt.plot(startpoint, function(startpoint),'mo')

# plt.xlim(x[[0,-1]])
# plt.grid()
# plt.xlabel('x')
# plt.ylabel('function(x)')
# plt.legend(['function(x)','df','function(x) min'])
# plt.title('Empirical local minimum: %s'%localmin[0])
# plt.show()
learningrates = np.linspace(1e-10,1e-1,50)
training_epochs = np.round(np.linspace(10,500,40))

# initialize matrix to store results
finalres = np.zeros((len(learningrates),len(training_epochs)))



# loop over learning rates
for Lidx,learningRate in enumerate(learningrates):

  # loop over training epochs
  for Eidx,trainEpochs in enumerate(training_epochs):

    # run through training (again fixing starting location)
    localmin = 1.6
    for i in range(int(trainEpochs)):
      grad = deriv(localmin)
      localmin = localmin - learningRate*grad

    # store the final guess
    finalres[Lidx,Eidx] = localmin

fig,ax = plt.subplots(figsize=(7,5))

plt.imshow(finalres.T,extent=[learningrates[0],learningrates[-1],training_epochs[0],training_epochs[-1]],
           aspect='auto',origin='lower',vmin=-1.45,vmax=-1.2)

plt.xlabel('Learning rate')
plt.ylabel('Training epochs')
plt.title('Final guess')
plt.colorbar()
plt.show()
