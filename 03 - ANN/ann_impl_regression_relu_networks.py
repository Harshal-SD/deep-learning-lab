import numpy as np 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn 

def regression_two_coords(x, y):

    # create an ann model
    Annreg = nn.Sequential(
        nn.Linear(1,1),
        nn.ReLU(),
        nn.Linear(1,1)
    )

    learning_r = 0.05

    lossfunc = nn.MSELoss()

    optimizer = torch.optim.SGD(Annreg.parameters(),lr=learning_r)

    # Training model

    epochs = 500
    losses = torch.zeros(epochs)


    ## Train the model!
    for epochi in range(epochs):
    # forward pass
        yHat = Annreg(x)

        # compute loss
        loss = lossfunc(yHat,y)
        losses[epochi] = loss

        # backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    predictions = Annreg(x)
    testloss = (predictions-y).pow(2).mean()
    print(len(testloss))
    return predictions, testloss.detach(), losses

def create_data(m):
    x = torch.randn(50,1)
    y = m*x + torch.randn(50,1)/2
    return x, y


# plt.plot(losses.detach(),'o',markerfacecolor='w',linewidth=.1)
# plt.plot(epochs,testloss.detach(),'ro')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Final loss = %g' %testloss.item())
# plt.show()
     
     
# plt.plot(x,y,'bo',label='Real data')
# plt.plot(x,predictions.detach(),'rs',label='Predictions')
# plt.title(f'prediction-data r={np.corrcoef(y.T,predictions.detach().T)[0,1]:.2f}')
# plt.legend()
# plt.show()