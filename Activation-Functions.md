# Activation Functions

A good example in the context of CNNs can be found [here.](https://github.com/BattmannWann/The-VizDoom-Experience/wiki/Initial-Project-Notes#cnn-definition).

As a quick recap:

- **Activation functions** apply a linear or non-linear transformation and **decide whether a neuron should be activated or not**
  
- Linear activation functions on their own aren't adequate enough. Having a network of only linear transformations means it is just a stacked linear regression model

- With **non-linear transformations** in between, the **network can learn better and perform more complex tasks**

- We want to apply an activation function ***after each layer***

## Popular Choices

There are many different kinds of activation function, however, these are some of the most common:

### Step Function
<img width="766" height="548" alt="Step_Function" src="https://github.com/user-attachments/assets/88e82cf8-4356-4f61-8b97-59f9b1cfa113" />


This function taken in an input and will take a 'step' if the input is greater than some defined threshold. While it is not used in practice, it is an easy way to demonstrate the activation of a neuron.

### Sigmoid
<img width="586" height="545" alt="Sigmoid_Function" src="https://github.com/user-attachments/assets/3d1fcb80-30f2-4707-a551-6631d4ac64fc" />

Useful as it outputs a probability between 0 and 1. Most commonly used in binary classification problems, in the last layer. 

### Hyperbolic Tangent (TanH)
<img width="637" height="568" alt="TanH_Function" src="https://github.com/user-attachments/assets/075a9958-ae76-4069-878c-a6f92136a9f5" />

Essentially a scaled and slightly shifted sigmoid function, in which the output value is between -1 and +1. This is a good choice for hidden layers.

### ReLU
<img width="640" height="556" alt="ReLU_Function" src="https://github.com/user-attachments/assets/9030750e-0948-4f48-9c3e-8020e36ec215" />

Most popular choice for hidden layers. Simply, ReLU outputs 0 for negative values, or give the input as an output as a positive value. This can be thought of as a linear function for positive values, but is in fact non-linear. 

### Leaky ReLU
<img width="748" height="572" alt="Leaky_ReLU_Function" src="https://github.com/user-attachments/assets/c0ed6fae-c612-41d9-bb93-97e4027fc621" />


Slightly modified and improved version of the standard ReLU. Still outputs in the input for x greater than 0, but instead of outputting 0 for negative values, the output is the input multiplied by some factor, which is typically very small.

Why is this necessary? With a normal ReLU, negative values are 0, which means later when calculating gradients using backpropagation this is also 0. This means that the weights are never updated, and as such the neurons don't end up learning anything (referred to as dead neurons). A good way to determine if this should be used instead is by keeping an eye on the weights. If they aren't getting updated, then the leaky variation should be used instead. 

### Softmax
<img width="780" height="564" alt="Softmax_Function" src="https://github.com/user-attachments/assets/d00d145f-0b87-4c3d-a8f3-313dc97dceaf" />

Squashes in inputs to be outputs between 0 and 1, in terms of calculating probabilities for multiclass problems. This is the difference between using this and the sigmoid, which is typically more for binary classification problems. 

## Activatiomn Functions in Code

There are two approaches to using activation functions:

1. **Have the activation functions as part of the custom nn.Module subclass constructor**: I.e. these are defined as class members which are simply called in the forward pass function

   ```python
   class NeuralNet(nn.Module):

       def __init__(self, input_size, hidden_size):

           super(NeuralNet, self).__init__()
           self.linear1 = nn.Linear(input_size, hidden_size)
           self.relu = nn.ReLU() #like here
           self.linear2 = nn.Linear(hidden_size, 1)
           self.sigmoid = nn.Sigmoid() # and here


        def forward(self, x):
           out = self.linear1(x)
           out = self.relu(out)
           out = self.linear2(out)
           out = self.sigmoid(out)

           return out

   ```

   <br>

2. **Call these directly in the forward pass function**: Instead of having them as class members, simply call the activation functions on the desired content in the forward function

   ```python
    class NeuralNet(nn.Module):

       def __init__(self, input_size, hidden_size):

           super(NeuralNet, self).__init__()
           self.linear1 = nn.Linear(input_size, hidden_size)
           self.linear2 = nn.Linear(hidden_size, 1)

        def forward(self, x):

            out = torch.relu(self.linear1(x))
            out = torch.sigmoid(self.linear2(x))

            return out
   ```

All activation functions can be called under the format of: `nn.NameOfActivationFunctionHere`

- `nn.ReLU()`
- `nn.Sigmoid()`
- `nn.TanH()`
- `nn.LeakyReLU`
- `nn.Softmax()`

Or instead as part of the torch API under the format of: `torch.activationfunctionhere`:

- `torch.relu()`
- `torch.sigmoid()`
- `torch.softmax()`
- `torch.tanh()`

However, ***the best bet is to use the `nn.` method as sometimes the torch API doesn't have them all***. If we want to use only the torch API then we must import: 

```python
import torch.nn.functional as F

F.softmax()
```

And call our activation using `F.activationfunction`.

---

The notebook for this can be found here: [Activation_Functions.ipynb](https://github.com/user-attachments/files/23308492/Activation_Functions.ipynb)
