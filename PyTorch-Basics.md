# PyTorch Tutorial

>*The following notes have been composed from the tutorial by [Partick Loeber](https://www.youtube.com/watch?v=c36lUUr864M) on YouTube. Any additional content that has been taken elsewhere will be appropriately referenced.*
>
>**This is a comprehensive tutioral and will cover many aspects of PyTorch.**

---


## 1. Basic PyTorch Tensors

This covers importing PyTorch, creating and manipulating simple tensors, and the common functions available for tenros


```python
import torch
import numpy as np
```

#### Creating Tensors

Tensors are what numpy would refer to as arrays. PyTorch tensors offer many of the functionalities of numpy, and share many methods.

To create a tensor, we use the following:


```python
tensor = torch.tensor([1,2,3])
```

#### Properties

Properties of a tensor can be inspected in the same way as numpy arrays:


```python
print(f"The type of tensor is: {type(tensor)} \n The data type of the tensor is: {tensor.dtype} \n The size of the tensor is: {tensor.size()}")
```

    The type of tensor is: <class 'torch.Tensor'> 
     The data type of the tensor is: torch.int64 
     The size of the tensor is: torch.Size([3])
    

#### Manipulations

Tensors can be manipulated in many of the same ways as numpy arrays. This includes (**elementwise**) addition, subtraction, multiplication, division, and reshaping. 


```python
x = torch.tensor([1,2,3])
y = torch.tensor([1,2,3])

# For the variations, an underscore represents an IN-PLACE operation, i.e. the result will be stored in the variable automatically
# Below are mathematical operations

x_plus_y = x + y # or instead x.add_(y) for in-place and z = x.add(y) this carries on out in the same pattern...
print(f"Addition of {x} + {y} yields: \n\n {x_plus_y} \n\n")

x_minus_y = x - y # or instead x.sub_(y)
print(f"Subtraction of {x} - {y} yields: \n\n {x_minus_y} \n\n")

x_mul_y = x * y # or instead x.mul_(y)
print(f"Multiplication of {x} * {y} yields: \n\n {x_mul_y} \n\n")

x_div_y = x / y # or instead x.div_(y)
print(f"Division of {x} / {y} yields: \n\n {x_div_y} \n\n")

# The following is an example of reshaping
z = torch.tensor([[1,2,3], [4,5,6]])
z_into_vector = z.view(6)

print(f"The original size of \n{z}\n is: {z.size()}. \n\n We can reshape this into a flat vector of size 6 (i.e. 2 * 3): {z_into_vector} \n\n")

# The following is an example of slicing
print(f"Using \n{z}\n\n")
print(f"We can view the 1st row: {z[0, :]}")
print(f"We can see the first column: {z[:,1]}")
print(f"We can see row 2, column 3: {z[1,2]} \n\n")


# We can retrieve a single element from a tensor with tensor.item(); MUST BE A SINGLE VALUE TENSOR
print(f"The value of z[1,1] is: {z[1,1].item()} \n\n")


# We can create a random valued tensor using tensor.rand(size_here)
print(f"We can create a tensor with random values: \n\n  {torch.rand(4,4)} \n\n")

# We can create a tensor filled with a specified value or with ones or zeros
print(f"We can create a tensor of ones: \n {torch.ones(3,3)} \n\n a tensor of zeros: \n {torch.zeros(3,3)} \n\n")
```

    Addition of tensor([1, 2, 3]) + tensor([1, 2, 3]) yields: 
    
     tensor([2, 4, 6]) 
    
    
    Subtraction of tensor([1, 2, 3]) - tensor([1, 2, 3]) yields: 
    
     tensor([0, 0, 0]) 
    
    
    Multiplication of tensor([1, 2, 3]) * tensor([1, 2, 3]) yields: 
    
     tensor([1, 4, 9]) 
    
    
    Division of tensor([1, 2, 3]) / tensor([1, 2, 3]) yields: 
    
     tensor([1., 1., 1.]) 
    
    
    The original size of 
    tensor([[1, 2, 3],
            [4, 5, 6]])
     is: torch.Size([2, 3]). 
    
     We can reshape this into a flat vector of size 6 (i.e. 2 * 3): tensor([1, 2, 3, 4, 5, 6]) 
    
    
    Using 
    tensor([[1, 2, 3],
            [4, 5, 6]])
    
    
    We can view the 1st row: tensor([1, 2, 3])
    We can see the first column: tensor([2, 5])
    We can see row 2, column 3: 6 
    
    
    The value of z[1,1] is: 5 
    
    
    We can create a tensor with random values: 
    
      tensor([[0.1488, 0.4869, 0.4999, 0.8970],
            [0.2176, 0.9005, 0.5645, 0.1970],
            [0.8431, 0.7048, 0.8217, 0.3470],
            [0.0140, 0.8858, 0.0649, 0.3061]]) 
    
    
    We can create a tensor of ones: 
     tensor([[1., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.]]) 
    
     a tensor of zeros: 
     tensor([[0., 0., 0.],
            [0., 0., 0.],
            [0., 0., 0.]]) 
    
    
    

#### Conversions

Tensors can be created from numpy arrays and vice versa


```python
numpy_array = np.array([1,2,3,4,5])
torch_tensor = torch.tensor([6,7,8,9,10])

print(type(numpy_array))
print(type(torch_tensor))
print()

torch_to_numpy = torch_tensor.numpy()
print(type(torch_to_numpy))

numpy_to_torch = torch.from_numpy(numpy_array)
print(type(numpy_to_torch))
```

    <class 'numpy.ndarray'>
    <class 'torch.Tensor'>
    
    <class 'numpy.ndarray'>
    <class 'torch.Tensor'>
    

#### Using CUDA

If the device has CUDA installed, then it can be checked for and used as follows:


```python
if torch.cuda.is_available():

    print("CUDA is available")

    device = torch.device("cuda")
    tensor = torch.ones(6, device = device)

    print(tensor)

else: 

    print("CUDA is not available.")

```

    CUDA is available
    tensor([1., 1., 1., 1., 1., 1.], device='cuda:0')
    

Moving a tensor to the GPU can also be done using `tensor.to(device)`. 

An important note, however, is that numpy DOES NOT operate on the GPU. Thus, if we want to convert a GPU tensor to a numpy array, we first have to move it to the cpu (i.e. `tensor.to("cpu")`)

---

## 2. Autograd

#### Enabling Gradients

If we plan to use calculations with gradients, then good practice is to enable this on tensor creation (as this is False by default):


```python
x = torch.ones(10, requires_grad = True)
print(x)
```

    tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.], requires_grad=True)
    

#### Disabling Gradients

If we later on decide we want to stop tracking gradients, then we can use three options:



```python
#1. In-place change
#x.requires_grad_(False)
#print(x)

#2. Create a new tensor with same data
# y = x.detach()
# print(x)
# print(y)

#3. Iterate over our tensor wihout gradients
#with torch.no_grad():

    # y = x + 2
    # print(x)
    # print(y)
```

#### Detailed Overview

What actually happens here is that PyTorch will create a computational graph. We can see this by doing:


```python
y = x + 2
```

We can first visualise this as follows:

<img width="1145" height="716" alt="Computational Graph of y = x + 2" src="https://github.com/user-attachments/assets/e055fc89-3c0b-4d4a-8dd1-407aefd4989a" />

- This is a node with inputs (x, 2) and outputs (y), featuring an operation (+).
- First, a froward pass is done. This is the operation `x + 2` to compute the output `y`
<br><br>
- Second, when the forward pass is done, PyTorch will automatically store a function used for backpropagation to get gradients. This is represented by `grad_fn` with our function being `Add_Backward` for calculating gradients

- PyTorch will demonstrate this when printing a tensor


```python
# We can better illustrate this with a new example
z = y * y * 2
z = z.mean()
print(z)
```

    tensor(18., grad_fn=<MeanBackward0>)
    

To then calculate gradients, use the `torch.backward()` function. In our example, this would be 
## $$\frac{dz}{dx}$$

After doing this, our original tensor will then store gradients, and will be accumulated into the `.grad` attribute:


```python
z.backward()

print(f"After backprop: {x.grad}")
```

    After backprop: tensor([1.2000, 1.2000, 1.2000, 1.2000, 1.2000, 1.2000, 1.2000, 1.2000, 1.2000,
            1.2000])
    

In the background, this actually calculates the vector Jacobian Product, the Jacobian matrix multiplied with a vector to produce a vector of gradients:

<img width="721" height="226" alt="Jacobian_Product" src="https://github.com/user-attachments/assets/bf352ccb-4d43-454b-9e51-499cc561b1ac" />


A good way to demonstrate this is with a dummy training example:


```python
weights = torch.ones(4, requires_grad = True)

for epoch in range(4):  #for each training iteration

    model_output = (weights*3).sum() #do a calculation on our weights
    model_output.backward() #accumulate the gradients

    print(weights.grad) #print the gradient accumulations at each step

    #good practice is to only accumulate per learning epoch, and as such we should zero the gradients each time using the in-place
    #Comment this out to see the difference
    weights.grad.zero_()

print("\n\n")

#This is the exact setup used when using an optimiser:

# weights2 = torch.ones((4,4,4), requires_grad = True)
# print(weights2)

# optimiser = torch.optim.SGD(weights2, lr = 0.01) #Stochastic Gradient Descent, with learning rate (lr)
# optimiser.step() #take an interation step
# optimiser.zero_grad() #clear gradients before next step or operation
```

    tensor([3., 3., 3., 3.])
    tensor([3., 3., 3., 3.])
    tensor([3., 3., 3., 3.])
    tensor([3., 3., 3., 3.])
    
    
    
    

---

## 3. Backpropagation

The key operator of backpropagation is the **chain rule**: 

> ***"The chain rule is the mathetmatical process used to calculate the derivative of a function by chaining together the derivatives of the functions that make it up"*** - [Dr. John H Williamson](https://www.gla.ac.uk/schools/computing/staff/johnwilliamson/)

This can be expressed in mathematical notation:

For a function that is composed of other functions, $f(g(x))$, the chain rule is formally written as:

$$ \frac{d}{dx} [{f(g(x))}] = \frac{df(g(x))}{dx} \cdot \frac{d(g(x))}{dx}$$

This is best explained using an example:

<img width="1573" height="439" alt="Chain Rule Starting Example" src="https://github.com/user-attachments/assets/02511f52-e17d-4647-87d5-e3dd4b04593d" />


1. **We begin with the input $x$**
2. **We then apply function $a$ to $x$ to produce the output $y$**
3. **Output $y$ is then used as the input for the second function $b$ to produce the final output $z$**

The next step in this process is to **minimise $z$**. In other words, we want to know the derivative of $z$ with respect to $x$, and this is where the chain rule comes into play:

<img width="1147" height="424" alt="Chain Rule Derivatives" src="https://github.com/user-attachments/assets/0a289d41-447d-4061-ab8e-fbd86fd40c23" />


What this is saying is that we:

1. **First compute the derivative of $z$ with respect to $y$**
2. **Then, multiply this with the derivative of $y$ w.r.t $x$**
3. **This results in the final derivative of $z$ w.r.t $x$**

<img width="1617" height="1021" alt="Chain Rule Final" src="https://github.com/user-attachments/assets/376c6c4d-8cde-40e5-9d09-71ddcbab9ee2" />


<br><br>
This leads us onto the next concept of a **computational graph**:

- For every operation done with tensors, PyTorch creates a graph, where at each node we apply one operation or function with some inputs to get an output

- This can be any operation or function

The below showcases an example computational graph with a multiplication function:

<img width="1352" height="748" alt="Comp_Graph_Mult" src="https://github.com/user-attachments/assets/b6aa9616-1b04-4cff-b2ee-6c707d1bd053" />


- At each node, we can caluclate the **local gradients**, which are used later in the chain rule to obtain the final gradient

- In this example, the local gradients are

    - ## $$\frac{dz}{dx} = \frac{d x\cdot y}{dx} = y$$

    - ## $$\frac{dz}{dy} = \frac{d x \cdot y}{dy} = x$$
 
- Local gradients are easy since we know the function being used

- We want these local gradients since our graph is typically comprised of several operations. Computing these means that we can compute a ***loss fucntion*** at the end of the computation, with the aim of minimising this

- To obtain this, we need to calculate the gradient of this loss w.r.t. with our parameter $x$ in the beginning, using the ***chain rule***:

<img width="1115" height="687" alt="Comp_Graph_Gradients" src="https://github.com/user-attachments/assets/34fd77fa-5b33-4e9b-9ad6-1c1b46099d0d" />

### Summary

The whole concept consists of three main parts:

<div style = "background-color: #2a6052; text-align: center; color: #2a6052;">Green</div>

1. **Forward Pass**: Apply all functions and compute the loss

<div style = "background-color: #2a6052; text-align: center; color: #2a6052;">Green</div>

<br>

<div style = "background-color: #036bee; text-align: center; color: #036bee">Blue</div>

2. **Compute Local Gradients**: At each node, the local gradient is calculated

<div style = "background-color: #036bee; text-align: center; color: #036bee">Blue</div>

<br>

<div style = "background-color: #d34222; text-align: center; color: #d34222">Red</div>

3. **Backwards Pass**: Compute the gradient of the loss w.r.t to the weights/parameters using the Chain Rule

<div style = "background-color: #d34222; text-align: center; color: #d34222">Red</div>

<br>

To illustrate this better, we can use a more concrete example that uses linear regression:

> ***Fundamentally, the fitting of a line to observed data, which generally involves finding an approximating function to represent some data. It assumes that the underlying process generating the observed data involves a LINEAR RELATIONSHIP*** <br><br>
> **Relationship and Parameters**: In its simplest one-dimensional form, linear regression seeks to estimate the unknown parameters; gradient ($m$) and offset ($c$) for the line equation $y = mx + c$

- Our output is modelled as a linear combination of some weights and an input. This is represented by
  ## $$\hat{y} = w \cdot x$$

- Need to formluate a loss function. Normally, this would be the likes of the mean squared error, but for simplity the example uses the standard squared error; i.e. the difference of the predicted y, minus the actual y squared:

  ## $$(\hat{y} - y)^{2}$$


- We want to minimise the loss. To do this, we want to know the derivative of the loss w.r.t to the weights

- Overall this looks like:

<img width="1082" height="695" alt="Backprop_Process_Summary" src="https://github.com/user-attachments/assets/0bad0b1b-22b9-46f3-b16c-7b128c8d7fe6" />

> *Note that we are not interested in using x or y as these values are fixed. We are interested in the derivative of the loss w.r.t our weights*

Given:

- $x = 1$
- $y = 1$
- $w = 1$

Our Example would work as follows:

<img width="1112" height="692" alt="Backprop_Process_Summary_2" src="https://github.com/user-attachments/assets/4e7319ee-3ff4-4f36-bfa2-c79ef73c2090" />

---

### PyTorch Implementation

While diagrams and written explanations are helpful, it would be beneficial to see an implementation. 

The following implements the summary example:


```python
#Inputs
x = torch.tensor(1.0)
y = torch.tensor(2.0)

weights = torch.tensor(1.0, requires_grad = True)

#Functions
# torch.mul()
#torch.sub()
#torch.square()

#Forward Pass 1
y_hat = weights.mul(x)
loss = torch.square(y_hat.sub(y))

print(loss)

#Backward Pass 1
loss.backward()
print(weights.grad)



```

    tensor(1., grad_fn=<PowBackward0>)
    tensor(-2.)
    

---

## Summary So Far

Below represents what we want to achieve and how PyTorch lets us do it:

- **Prediction**: PyTorch Model

- **Gradient Computation**: Autograd package

- **Loss Computation**: PyTorch Loss

- **Parameter Updates**: PyTorch Optimiser


For a step by step comparison between manual implementation and the PyTorch implementation, consult the following example:

### Manual Everything


```python
# Computing every step manually

# Will use linear regression: f = weights * input_x

#Here, this is: f = 2 * input_x
x = np.array([1,2,3,4], dtype = np.float32)
y = np.array([2,4,6,8])

weights = 0.0 #start at nothing

#Model Output, using PyTorch convention method name
def forward(x):
    return weights * x

#Loss using the Mean Squared Error (MSE)
def loss(y_actual, y_pred):
    return np.mean(np.square(y_pred - y_actual))

#gradient
#Objective_Function (J) = MSE = 1/N * (weights - x_input - y)**2 i.e. (prediction - actual)^2
# Therefore, the derivative of J = dJ / dw = 1/N 2*x (w*x - y); numerical computed derivative

def gradient(x, y, y_predicted):
    # return np.mean(np.dot(2*x, y_predicted - y)) #np.dot returns a scalar and thus, .mean won't do anything. need to use:
    return np.dot(2*x, y_predicted - y) / len(x)

print(f"Prediction before training: f(5) = {forward(5):.3f}")

#Training: Parameters
learning_rate = 0.01
n_iterations = 20

for epoch in range(n_iterations):

    # First, calculate the prediction. In this case, it is the forward pass
    y_pred = forward(x)

    #loss
    l = loss(y, y_pred)

    #gradients
    dw = gradient(x, y, y_pred)

    #update weights. 
    #Using gradient descent means we go in the negative direction of the gradient
    weights -= learning_rate * dw

    if epoch % 1 == 0:

        print(f"epoch: {epoch+1}, weight: {weights:.3f}, loss: {l:.8f}")

#What should be seen here is that our weights are increased at each step, and our loss
#decreased at each step. More steps = better
print(f"Prediction after training: f(5) = {forward(5):.3f}")
```

    Prediction before training: f(5) = 0.000
    epoch: 1, weight: 0.300, loss: 30.00000000
    epoch: 2, weight: 0.555, loss: 21.67499970
    epoch: 3, weight: 0.772, loss: 15.66018747
    epoch: 4, weight: 0.956, loss: 11.31448596
    epoch: 5, weight: 1.113, loss: 8.17471545
    epoch: 6, weight: 1.246, loss: 5.90623234
    epoch: 7, weight: 1.359, loss: 4.26725273
    epoch: 8, weight: 1.455, loss: 3.08308991
    epoch: 9, weight: 1.537, loss: 2.22753220
    epoch: 10, weight: 1.606, loss: 1.60939268
    epoch: 11, weight: 1.665, loss: 1.16278565
    epoch: 12, weight: 1.716, loss: 0.84011311
    epoch: 13, weight: 1.758, loss: 0.60698174
    epoch: 14, weight: 1.794, loss: 0.43854442
    epoch: 15, weight: 1.825, loss: 0.31684821
    epoch: 16, weight: 1.851, loss: 0.22892260
    epoch: 17, weight: 1.874, loss: 0.16539653
    epoch: 18, weight: 1.893, loss: 0.11949923
    epoch: 19, weight: 1.909, loss: 0.08633806
    epoch: 20, weight: 1.922, loss: 0.06237932
    Prediction after training: f(5) = 9.612
    

### PyTorch: Gradients


```python
# Computing gradients using PyTorch
#For the rest, see below or PyTorch_Basic_Pipeline.ipynb

# Will use linear regression: f = weights * input_x

#Here, this is: f = 2 * input_x
x = torch.tensor([1,2,3,4], dtype = torch.float32)
y = torch.tensor([2,4,6,8], dtype = torch.float32)

#start at nothing, now has to be a tensor
weights = torch.tensor(0.0, dtype = torch.float32, requires_grad = True)

#Model Output, using PyTorch convention method name
def forward(x):
    return weights * x

#Loss using the Mean Squared Error (MSE)
def loss(y_actual, y_pred):
    return torch.mean(torch.square(y_pred - y_actual))

#Don't need to manually calculate the gradients, PyTorch does this for us

print(f"Prediction before training: f(5) = {forward(5):.3f}")

#Training: Parameters
learning_rate = 0.01
n_iterations = 20

for epoch in range(n_iterations):

    # First, calculate the prediction. In this case, it is the forward pass
    y_pred = forward(x)

    #loss
    l = loss(y, y_pred)

    #gradients, this is now eqaul to backward pass
    l.backward() #dl/dw i.e. derivative of the loss w.r.t the weights

    #update weights. 
    #Using gradient descent means we go in the negative direction of the gradient
    #This shouldn't be part of the computational graph, thus, need to do the following

    with torch.no_grad():
        weights -= learning_rate * weights.grad

    #Need to zero the gradients, as every time we call backward() it will write
    #gradients and accumulate, storing it in the `.grad` member (weights.grad)
    weights.grad.zero_()

    if epoch % 1 == 0:

        print(f"epoch: {epoch+1}, weight: {weights:.3f}, loss: {l:.8f}")

#What should be seen here is that our weights are increased at each step, and our loss
#decreased at each step. More steps = better
print(f"Prediction after training: f(5) = {forward(5):.3f}")
```

    Prediction before training: f(5) = 0.000
    epoch: 1, weight: 0.300, loss: 30.00000000
    epoch: 2, weight: 0.555, loss: 21.67499924
    epoch: 3, weight: 0.772, loss: 15.66018772
    epoch: 4, weight: 0.956, loss: 11.31448650
    epoch: 5, weight: 1.113, loss: 8.17471695
    epoch: 6, weight: 1.246, loss: 5.90623236
    epoch: 7, weight: 1.359, loss: 4.26725292
    epoch: 8, weight: 1.455, loss: 3.08308983
    epoch: 9, weight: 1.537, loss: 2.22753215
    epoch: 10, weight: 1.606, loss: 1.60939169
    epoch: 11, weight: 1.665, loss: 1.16278565
    epoch: 12, weight: 1.716, loss: 0.84011245
    epoch: 13, weight: 1.758, loss: 0.60698116
    epoch: 14, weight: 1.794, loss: 0.43854395
    epoch: 15, weight: 1.825, loss: 0.31684780
    epoch: 16, weight: 1.851, loss: 0.22892261
    epoch: 17, weight: 1.874, loss: 0.16539653
    epoch: 18, weight: 1.893, loss: 0.11949898
    epoch: 19, weight: 1.909, loss: 0.08633806
    epoch: 20, weight: 1.922, loss: 0.06237914
    Prediction after training: f(5) = 9.612
    

### PyTorch: Model Prediction, Loss Parameter Updates


```python
# This will now give the full PyTorch pipeline 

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

    Prediction before training: f(5) = 0.430
    epoch: 1, weight: 0.286, loss: 26.00437927
    epoch: 2, weight: 0.519, loss: 18.09037018
    epoch: 3, weight: 0.713, loss: 12.59873009
    epoch: 4, weight: 0.874, loss: 8.78792095
    epoch: 5, weight: 1.009, loss: 6.14340687
    epoch: 6, weight: 1.122, loss: 4.30816126
    epoch: 7, weight: 1.216, loss: 3.03445220
    epoch: 8, weight: 1.294, loss: 2.15038157
    epoch: 9, weight: 1.360, loss: 1.53667581
    epoch: 10, weight: 1.414, loss: 1.11057198
    epoch: 11, weight: 1.460, loss: 0.81464326
    epoch: 12, weight: 1.498, loss: 0.60904062
    epoch: 13, weight: 1.530, loss: 0.46611607
    epoch: 14, weight: 1.557, loss: 0.36668321
    epoch: 15, weight: 1.579, loss: 0.29743022
    epoch: 16, weight: 1.598, loss: 0.24912025
    epoch: 17, weight: 1.614, loss: 0.21534303
    epoch: 18, weight: 1.628, loss: 0.19165194
    epoch: 19, weight: 1.639, loss: 0.17496079
    epoch: 20, weight: 1.648, loss: 0.16312820
    Prediction after training: f(5) = 9.134
    

---

What we can notice here is that PyTorch, using a model, requires more iterations compared to the manual implementation as we are using a model with bias, with randomly initialised values. To obtain the same results are the manual calculation, we can turn the bias off using "bias = False" in the model construction.

---

This notebook can be found here: [Pytorch_basics.md](https://github.com/user-attachments/files/23308314/Pytorch_basics.md)


