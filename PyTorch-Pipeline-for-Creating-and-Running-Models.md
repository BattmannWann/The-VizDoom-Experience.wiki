# Basic Pipeline for PyTorch

This consists of the following:

1. **Design Model**: This includes denoting the input, output size, and forward pass
2. **Construct Loss and Optimiser**
3. **Training Loop**: This requires several iterations until desired result (usually)
   
    - **Forward Pass**: Compute the prediction
    - **Backward Pass**: Compute gradients
    - **Update Weights**

The following example is based on the linear regression with gradient descent example in the notes.


```python
import torch
import torch.nn as nn #default neural network package
# Computing everything using PyTorch

# Will use linear regression: f = weights * input_x
#Here, this is: f = 2 * input_x

#x and y now need to be 2D, where no. of rows is the no. of samples,
#where for each row we have the number of features
x = torch.tensor([[1],[2],[3],[4]], dtype = torch.float32)
y = torch.tensor([[2],[4],[6],[8]], dtype = torch.float32)

x_test = torch.tensor([5], dtype = torch.float32)

n_samples, n_features = x.shape #4 features per sample this works out as for this example


#Don't need weights anymore as this will be apart of the PyTorch model

#Model Output
#This has been changed from a manual implementation as well, with a PyTorch model
#Nomrally this would be self-defined, subclassing nn.Model, however, linear regression
#is a trivial task. nn.Linear is a single-layered model

input_size = n_features #1
output_size = n_features #1

model = nn.Linear(input_size, output_size)

# Don't want to compute the loss manually anymore
loss = nn.MSELoss()

#Don't need to manually calculate the gradients, PyTorch does this for us

#For printing this, model(number_here), number_here needs to be a tensor
print(f"Prediction before training: f(5) = {model(x_test).item():.3f}")

#Training: Parameters
learning_rate = 0.01
n_iterations = 20

#Need to specify loss before training. This is a callable function
loss = nn.MSELoss() 

#Since we no longer have weights, we need to change it as follows:
optimiser= torch.optim.SGD(model.parameters(), lr = learning_rate)

for epoch in range(n_iterations):

    # First, calculate the prediction. In this case, it is the forward pass. Simply, call model
    y_pred = model(x)

    #loss
    l = loss(y, y_pred)

    #gradients, this is now eqaul to backward pass
    l.backward() #dl/dw i.e. derivative of the loss w.r.t the weights

    #update weights. This doesn't need to be done manually anymore
    optimiser.step()

    #Need to zero the gradients, as every time we call backward() it will write
    #gradients and accumulate. In this case, we want to zero the oprimiser now
    optimiser.zero_grad()

    if epoch % 1 == 0:

        #To print, we need to unpack the parameters:
        [weights, bias] = model.parameters()

        print(f"epoch: {epoch+1}, weight: {weights[0][0].item():.3f}, loss: {l:.8f}")

#What should be seen here is that our weights are increased at each step, and our loss
#decreased at each step. More steps = better
print(f"Prediction after training: f(5) = {model(x_test).item():.3f}")
```

    Prediction before training: f(5) = -3.188
    epoch: 1, weight: -0.092, loss: 55.90659714
    epoch: 2, weight: 0.249, loss: 38.79356384
    epoch: 3, weight: 0.533, loss: 26.91918564
    epoch: 4, weight: 0.770, loss: 18.67979813
    epoch: 5, weight: 0.967, loss: 12.96265411
    epoch: 6, weight: 1.131, loss: 8.99564171
    epoch: 7, weight: 1.268, loss: 6.24300957
    epoch: 8, weight: 1.382, loss: 4.33300877
    epoch: 9, weight: 1.477, loss: 3.00769329
    epoch: 10, weight: 1.556, loss: 2.08807826
    epoch: 11, weight: 1.622, loss: 1.44997048
    epoch: 12, weight: 1.677, loss: 1.00719488
    epoch: 13, weight: 1.723, loss: 0.69995558
    epoch: 14, weight: 1.761, loss: 0.48676217
    epoch: 15, weight: 1.793, loss: 0.33882549
    epoch: 16, weight: 1.819, loss: 0.23616880
    epoch: 17, weight: 1.841, loss: 0.16493089
    epoch: 18, weight: 1.860, loss: 0.11549433
    epoch: 19, weight: 1.875, loss: 0.08118495
    epoch: 20, weight: 1.888, loss: 0.05737216
    Prediction after training: f(5) = 9.561
    

Because of further randomisation and a different optimiser, the learning appears to be worse. 
However, this just requires tweaks to the parameters

--- 

## Defining a Custom Model

In spirit of the above example, we can define a custom linear regression model as follows:



```python
#Must be a subclass
class LinearRegression(nn.Module):

    def __init__(self, input_dim, output_dim):
        super(LinearRegression, self).__init__()

        #define layers
        self.lin = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.lin(x)

model = LinearRegression(input_size, output_size)
```

---

## Full Linear Regression Example


```python
# Recap, what are our steps?

#1) Design Model (input, output_size, forward_pass)

#2) Constrcut loss and optimiser

#3) Training loop:

    # - Forward Pass: Compute prediction and loss
    # - Backward Pass: Compute gradients
    # - Update weights

#Imports
import torch
import torch.nn as nn #Neural Network module

import numpy as np #for data transformations
from sklearn import datasets #for creating a regression dataset

import matplotlib.pyplot as plt

#0) Prepare data
x_numpy, y_numpy = datasets.make_regression(n_samples = 100, n_features = 1, noise = 20, random_state = 1) #standard dtype is double (float64)

x_torch = torch.from_numpy(x_numpy.astype(np.float32)) #Want to convert these to float32 (single)
y_torch = torch.from_numpy(y_numpy.astype(np.float32)) #The want to reshape y into column vector

y_torch = y_torch.view(y_torch.shape[0], 1)
n_samples, n_features = x_torch.shape

#1) Model

#For linear regression, this will just be one layer

input_size = n_features
output_size = 1 #value per sample

model = nn.Linear(input_size, output_size)


#2) Loss and optimiser

learning_rate = 0.01

criterion = nn.MSELoss() #callable function
optimiser = torch.optim.SGD(model.parameters(), lr = learning_rate) #stochasti grdient descent


#3) raining loop
num_epochs = 100 #training iterations

for epoch in range(num_epochs):

    #forward pass and loss
    y_predicted = model(x_torch)
    loss = criterion(y_predicted, y_torch) #needs actual and predicted values to calculate loss

    #backward pass
    loss.backward() #does backpropagation and calculates the gradients

    #update weights
    optimiser.step() #updates weights
    optimiser.zero_grad() #Very IMPORTANT, must clear gradients such that previous gradients are not accumulated

    if (epoch + 1 % 10 == 0): #i.e. at every tenth step, 

        print(f"Epoch: {epoch + 1}, loss = {loss.item():.4f}")


#plot results

#final predictions after training model. We want to convert back to numpy, and as such must stop gradient tracking using detach, and 
#then convert to numpy
predicted = model(x_torch).detach().numpy()

plt.plot(x_numpy, y_numpy, 'ro') #starting data as red dots (ro)
plt.plot(x_numpy, predicted, 'b') #plot our generated/approximated functions

plt.show()


```


    
<img width="563" height="413" alt="Pyplot_Output" src="https://github.com/user-attachments/assets/2dcf7c8f-1f44-4522-bc16-9e8483408872" />



--- 

## Logistic Regression Example


```python
#Follows same design pipeline:

#1) Design Model (input, output_size, forward_pass)

#2) Constrcut loss and optimiser

#3) Training loop:

    # - Forward Pass: Compute prediction and loss
    # - Backward Pass: Compute gradients
    # - Update weights

#Imports
import torch
import torch.nn as nn

import numpy as np

from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split #Important for splitting our dataset into training and testing data

#0) Prepare data
bc = datasets.load_breast_cancer() #binary classification dataset, with goal of predicting cancer based on input features
x,y = bc.data, bc.target

n_samples, n_features = x.shape
print(f"Number of samples: {n_samples}, Number of features: {n_features}")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 1234)

#scale features to have zero mean and unit variance; ideal for logisitc regression
sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

x_train_torch = torch.from_numpy(x_train.astype(np.float32))
x_test_torch = torch.from_numpy(x_test.astype(np.float32))

y_train_torch = torch.from_numpy(y_train.astype(np.float32))
y_test_torch = torch.from_numpy(y_test.astype(np.float32))

y_train_torch = y_train_torch.view(y_train_torch.shape[0], 1)
y_test_torch = y_test_torch.view(y_test_torch.shape[0], 1)


#1) Model
#Our model will be a linear combination of weights and a bias
#f = w*x + b, sigmoid at the end for logisitc regression

class LogisticRegression(nn.Module):

    def __init__(self, n_input_features):

        #Only have one layer, with one class label at the end

        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(n_input_features, 1) #i.e. 30x1 in this example


    def forward(self, x):
        return torch.sigmoid(self.linear(x)) #i.e. y_predicted, returns a value between 0 and 1

model = LogisticRegression(n_features)


#2) Loss and optimiser

learning_rate = 0.01

criterion = nn.BCELoss() #Binary Cross Entropy Loss
optimiser = torch.optim.SGD(model.parameters(), lr = learning_rate)

#3) Training loop
num_epochs = 100

for epoch in range(num_epochs):

    #forward pass and loss
    y_predicted = model(x_train_torch)
    loss = criterion(y_predicted, y_train_torch)

    #backward pass
    loss.backward()

    #update weights
    optimiser.step()
    optimiser.zero_grad()

    if (epoch+1) % 10 == 0:
        print(f"\n Epoch: {epoch+1}, Loss:{loss.item():.4f}\n")


#Evaluation stage - SHOULD NOT BE A PART OF THE COMPUTATIONAL GRAPH, therefore must detach
with torch.no_grad():

    y_predicted = model(x_test_torch)
    y_predicted_classes = y_predicted.round()

    accuracy = y_predicted_classes.eq(y_test_torch).sum() / float(y_test_torch.shape[0]) #i.e. get a total of correct predictions
    print(f"Accuracy = {accuracy:.4f}")
```

    Number of samples: 569, Number of features: 30
    
     Epoch: 10, Loss:0.7144
    
    
     Epoch: 20, Loss:0.5479
    
    
     Epoch: 30, Loss:0.4529
    
    
     Epoch: 40, Loss:0.3925
    
    
     Epoch: 50, Loss:0.3506
    
    
     Epoch: 60, Loss:0.3195
    
    
     Epoch: 70, Loss:0.2955
    
    
     Epoch: 80, Loss:0.2763
    
    
     Epoch: 90, Loss:0.2605
    
    
     Epoch: 100, Loss:0.2472
    
    Accuracy = 0.8860
    
---

The notebook for this can be found here: [Pytorch_Basic_Pipeline.ipynb](https://github.com/user-attachments/files/23308436/Pytorch_Basic_Pipeline.ipynb)
