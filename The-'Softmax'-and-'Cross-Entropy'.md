# Softmax and Cross-Entropy

## Softmax

**Definition**: The softmax applies the exponential function to each element and then normalises this by dividing it by the sum of all the exponentials of the elements. 

**Why do this?**: The softmax essentially squashes an output to be between 0 and 1, providing ***probabilities***.

**Equation**: The equation is denoted as follows:
# $S(y_{i}) = \frac{e^{y_{i}}}{\Sigma \space e^{y_{j}}}$


**What would this look like?**: Diagrammatically, we can take the following example:

<div style = "text-align: center;">
<img width="781" height="453" alt="Softmax_Layer" src="https://github.com/user-attachments/assets/8bf0e658-1752-41a5-9e93-2f2c36bc196d" />
</div>



- A linear layer produces three outputs
- Those outputs are fed into a softmax layer as inputs
- The outputs of the softmax layer are probabilities, where the highest output of its inputs is given the highest probability and so on...
- Eventually, these probabilites are used to make a prediction; `pred_y`

**What would this look like in code?**:

#### In NumPy


```python
import numpy as np

def softmax(x):
    return np.exp(x) / np.sum(np.exp(x), axis = 0)

x = np.array([2.0, 1.0, 0.1])
outputs = softmax(x)

print(f"Linear -> {x} -> Softmax -> {outputs}")
```

    Linear -> [2.  1.  0.1] -> Softmax -> [0.65900114 0.24243297 0.09856589]
    

#### In PyTorch


```python
import torch 
import torch.nn as nn

x_torch = torch.tensor([2.0, 1.0, 0.1])
outputs_torch = torch.softmax(x_torch, dim = 0)

print(f"Linear -> {x_torch} -> Softmax -> {outputs_torch}")
```

    Linear -> tensor([2.0000, 1.0000, 0.1000]) -> Softmax -> tensor([0.6590, 0.2424, 0.0986])
    

---

## Cross Entropy

- **This measures the performance of a classification model**: Who's output is a probability between 0 and 1.
- **Loss**: Increases as the predicted probability diverges from the actual label. ***I.e. the better a prediction, the lower the cross entropy***
- **Benefit**: Can be used for multi-class problems

It is formulated as follows:

# $D(\hat{Y}, Y) = -\frac{1}{N} \cdot \Sigma \space Y_{i} \cdot log(\hat{Y_{i}})$

Using our example above, we see that its properties hold true:

***Take*** 
## $$Y = [1, 0, 0] \wedge \hat{Y} = [0.7, 0.2, 0.1] \rightarrow D(\hat{Y}, Y) = 0.35$$
## $$Y = [1, 0, 0] \wedge \hat{Y} = [0.1, 0.3, 0.6] \rightarrow D(\hat{Y}, Y) = 2.30$$


### Important Properties

- **$Y$**: Represents One-Hot encoded class labels, where a 1 is the correct label and a 0 is not.
- **$\hat{Y}$**: Represents softmax probabilities

## Code Adaptations

#### NumPy


```python
def cross_entropy(actual, predicted):
    return -np.sum(actual * np.log(predicted)) # this version isn't normalised but it could be using / float(predicted.shape[0])

#Must be on-hot encoded; i.e.
# if class 0: [1, 0, 0]
# if class 1: [0, 1, 0]
# if class 2: [0, 0, 1]
Y = np.array([1, 0, 0])

Y_pred_good = np.array([0.7, 0.2, 0.1]) #good as class 0 has the highest. Since class 0 is correct, this is good
Y_pred_bad = np.array([0.1, 0.3, 0.6]) #bad as class 0 has the lowest, terrible prediction

l1 = cross_entropy(Y, Y_pred_good)
l2 = cross_entropy(Y, Y_pred_bad)

print(f"Loss example 1: {l1:.4f}")
print(f"Loss example 2: {l2:.4f}")
```

    Loss example 1: 0.3567
    Loss example 2: 2.3026
    

#### PyTorch

Note that `nn.CrossEntropyLoss` applies nn.LogSoftMax and nn.NLLLoss (negative log likelihood loss). This means that there is ***NO Softmax in the last layer***, and we SHOULD NOT implement this ourselves.

Additionally,
- $Y$ has CLASS LABELS, and not one-hot encodings
- $\hat{Y}$ has RAW SCORES (i.e. logits), therefore no softmax here


```python
loss = nn.CrossEntropyLoss()

#class 0 is the correct label, not one-hot so just have a single label
Y = torch.tensor([0]) 

#Has size of n_samples x n_classes. In our case this means size 1x3
Y_pred_good = torch.tensor([[2.0, 1.0, 0.1]]) #raw values, no softmax applied
Y_pred_bad = torch.tensor([[0.5, 2.0, 0.3]])

loss_1 = loss(Y_pred_good, Y)
loss_2 = loss(Y_pred_bad, Y)

print(f"Loss example 1: {loss_1.item()}")
print(f"Loss example 2: {loss_2.item()}\n\n")

#With these loss values, we can now calculate the actual predictions:
_, prediction_1 = torch.max(Y_pred_good, 1)
_, prediction_2 = torch.max(Y_pred_bad, 1)

print(f"Prediction for example 1: {prediction_1}")
print(f"Prediction for example 2: {prediction_2}")
```

    Loss example 1: 0.4170299470424652
    Loss example 2: 1.840616226196289
    
    
    Prediction for example 1: tensor([0])
    Prediction for example 2: tensor([1])
    

## PyTorch Extended Example

What is good about PyTorch is that the loss allows for MULTIPLE samples:


```python
loss = nn.CrossEntropyLoss()

#samples = 3
Y = torch.tensor([2, 0, 1]) 

#Has size of n_samples x n_classes. In our case this means size 3x3
#for it to be a good prediction, we want the first sample to have label 2, second label 0, third label 1
Y_pred_good = torch.tensor([[0.1, 1.0, 2.1], [2.0, 1.0, 0.1], [0.1, 3.0, 0.1]]) 
Y_pred_bad = torch.tensor([[2.1, 1.0, 0.1], [0.1, 1.0, 2.1], [2.0, 0.1, 1.0]])

loss_1 = loss(Y_pred_good, Y)
loss_2 = loss(Y_pred_bad, Y)

print(f"Loss example 1: {loss_1.item()}")
print(f"Loss example 2: {loss_2.item()}\n\n")

#With these loss values, we can now calculate the actual predictions:
_, prediction_1 = torch.max(Y_pred_good, 1)
_, prediction_2 = torch.max(Y_pred_bad, 1)

print(f"Prediction for example 1: {prediction_1}")
print(f"Prediction for example 2: {prediction_2}")
```

    Loss example 1: 0.3018244206905365
    Loss example 2: 2.361704111099243
    
    
    Prediction for example 1: tensor([2, 0, 1])
    Prediction for example 2: tensor([0, 2, 0])
    

---
## How would a Nerual Network that Uses Softmax Look?

<img width="846" height="586" alt="Neural_Net_Softmax" src="https://github.com/user-attachments/assets/5d05f66d-8f0b-4036-920d-074e9fcdad4e" />

This is an example of a ***Multi-class problem***, where we take in an input and assign it with $n$ probabilities for the $n$ classes. The aim here is that one prediction will triumph the others on what class the input belongs to. In this case, we want a high probability for dog, and a low probability for cat. It would be simple to add more layers if we wanted to. 

This would look like the following in PyTorch:


```python
class MultiNeuralNet(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes):

        super(MultiNeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size) #i.e. input -> hidden
        
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_size, num_classes) # hidden -> classes

    def forward(self, x):

        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)

        #NO softmax at the end
        return out

model = MultiNeuralNet(input_size = 28*28, hidden_size = 5, num_classes = 3)
criterion = nn.CrossEntropyLoss() #this applies the softmax
```

The other example would be of a Binary Problem: 

<img width="844" height="579" alt="Neural_Net_Sigmoid" src="https://github.com/user-attachments/assets/67e6caf8-3714-4fa7-bc0d-b50b5dc6fbec" />

Instead of producing multiple predictions, the neural net outputs a single prediction, through a linear layer and then into a sigmoid function to turn it into a prediction between 0 and 1. This would take the original problem and instead frame the answer to whether or not the input is a dog (probability higher than 0.5 -> Yes, otherwise -> No). 

A key difference here is that we use `nn.BCELoss()` (Binary Cross-Entropy Loss) and apply a function at the end (the sigmoid). 

This would look like the following in PyTorch:


```python
class BinaryNeuralNet(nn.Module):

    def __init__(self, input_size, hidden_size):

        super(BinaryNeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size) #i.e. input -> hidden
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_size, 1) # hidden -> 1 output (i.e. the probability)

    def forward(self, x):

        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)

        #do sigmoid at the end
        y_pred = torch.sigmoid(out)
        return y_pred

model = BinaryNeuralNet(input_size = 28*28, hidden_size = 5)
criterion = nn.BCELoss()
```

---

The notebook can be found here: [PyTorch_Softmax_Cross-Entropy.ipynb](https://github.com/user-attachments/files/23314949/PyTorch_Softmax_Cross-Entropy.ipynb)

