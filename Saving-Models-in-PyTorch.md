# Saving Models in PyTorch

## Methods

There different methods for saving and then loading a model in PyTorch. The first is noted as a "lazy" approach as it doesn't consider the impact of its mechanisms for the future. The second is the recommended approach to ensure that the model can be safely saved and loaded:


### 1. Lazy Loading

This is the process of doing:

- **torch.save(arg, PATH)**: Can use tensors, models, or any dictionary as the parameter under `arg` for saving. It makes use of Python's pickle module to serialise the objects and save them. `PATH` is simply where it is to be stored.

- **torch.load(PATH)**: Simply loads in the saved parameter called when using `torch.save()`. This will likely be a model.


In code, this would look like: 

```python
import torch 
import torch.nn as nn

### COMPLETE MODEL AFTER TRAINING ###
torch.save(model, PATH)

# ... new file or later on in some code ...

# Load in the saved model; MUST make sure that the model class is defined somewhere however
model = torch.load(PATH)

#then can do some operations on the model, such as eval() etc...
model.eval()

```

**What is the Disadvantage to this?**: To understand why this is an issue, let's construct the following definition of the process:

- When we call `torch.save(model, PATH)` PyTorch serialises the entire model object using Python's pickle module. That means it stores:

    - *The model's parameters*: weights, biases, etc...
    - *The EXACT class definition*: I.e. the Python class name and where to find it (the module path)
    - *The directory structure*: where the class was defined
<br>

- This means we have the likes of:

    - ```python
      #in file project/models/network.py
      class Network(nn.Module):
          # implementation details here...

      ```

   - And when we save the model using `torch.save(model, "model.pt")` what PyTorch really does is take a note of:
 
       - ***"This model is an instance of `Network` from the module `project/models/network.py`"***

<br>

- **Why is this an issue?**: When PyTorch (via pickle) tries to re-import that EXACT model path (i.e. `from project.models.network import Network`) if ABSOLUTELY anything changes then `torch.load()` will FAIL, as it will be unable to find that exact class definition. We are greeted with the following error when this happens:

    ```python
    ModuleNotFoundError: No module named 'myproject.models.mynetwork'
    ```

<br><br>

## Recommended Approach

This is the process of doing:

- **torch.save(model.state_dict(), PATH)**: Simply saves the parameters. Since this can save disctionaries, this method works well
  
- **model.load_state_dict(torch.load(PATH))**: Careful consdieration for this method is that it DOESN'T take a path in as an argument, and instead it requires a dictionary. That is why we must call `torch.load(PATH)` inside.

In code, we would write:

```python
import torch
import torch.nn

### STATE DICTIONARY ###
torch.save(model.state_dict(), PATH)

# ... new file or later on in some code ...

#recover the model parameters by first initialising the model like normal, and then loading it with the state dict of the saved model
model = Model(*args, **kwargs)
model.load_state_dict(torch.load(PATH))

# can then use the model for evaluation, testing, etc...
model.eval()
```


## Additional Capabilities

### Can Save prety much Anything

An important factor of `torch.save()` is that it saves a lot of datatypes. In saving a dictionary, it DOESN'T just need to be the model's state dictionary. Taking advantage of this property, we can actually save a ***checkpoint within the training iterations***. This means that if for some reason training needs to be halted, we can save the progress and reload it later to continue training.

To illustrate this, take the following example:


```python
import torch
import torch.nn as nn
 
class BasicModel(nn.Module):

    def __init__(self, n_input_features):

        super(BasicModel, self).__init__()
        self.linear = nn.Linear(n_input_features, 1)


    def forward(self, x):

        y_pred = torch.sigmoid(self.linear(x))
        return y_pred

model = BasicModel(n_input_features = 6)

# do some training ...
#want to create a checkpoint in case training needs to be postponed

#Define parameters for an optimiser
learning_rate = 0.01
optimiser = torch.optim.SGD(model.parameters(), lr = learning_rate)

checkpoint = {
    "epoch": 90,
    "model_state": model.state_dict(),
    "optimiser": optimiser.state_dict()
    
} 

torch.save(checkpoint, "checkpoint.pth")
```


```python
# Can then load this in like normal...
loaded_checkpoint = torch.load("checkpoint.pth")
epoch = loaded_checkpoint["epoch"]

model_loaded = BasicModel(n_input_features = 6)
optimiser_loaded = torch.optim.SGD(model.parameters(), lr = 0) #lr doesn't matter as it will be loaded back in on load call

model_loaded.load_state_dict(checkpoint["model_state"])
optimiser_loaded.load_state_dict(checkpoint["optimiser"])

#Can see this is true by comparing the original (above above) and the loaded (above)
print(f"Original Model Params: \n{model.state_dict()}, \n\nOriginal Optimiser State Dict: \n{optimiser.state_dict()}\n\n")

print(f"Loaded Model Params: \n{model_loaded.state_dict()}, \n\nLoaded Optimiser State Dict: \n{optimiser_loaded.state_dict()}")
```

    Original Model Params: 
    OrderedDict([('linear.weight', tensor([[ 0.2885, -0.3373, -0.0075,  0.0963,  0.1860, -0.0886]])), ('linear.bias', tensor([0.0151]))]), 
    
    Original Optimiser State Dict: 
    {'state': {}, 'param_groups': [{'lr': 0.01, 'momentum': 0, 'dampening': 0, 'weight_decay': 0, 'nesterov': False, 'maximize': False, 'foreach': None, 'differentiable': False, 'fused': None, 'params': [0, 1]}]}
    
    
    Loaded Model Params: 
    OrderedDict([('linear.weight', tensor([[ 0.2885, -0.3373, -0.0075,  0.0963,  0.1860, -0.0886]])), ('linear.bias', tensor([0.0151]))]), 
    
    Loaded Optimiser State Dict: 
    {'state': {}, 'param_groups': [{'lr': 0.01, 'momentum': 0, 'dampening': 0, 'weight_decay': 0, 'nesterov': False, 'maximize': False, 'foreach': None, 'differentiable': False, 'fused': None, 'params': [0, 1]}]}
    

### Using a GPU

For saving and loading on a CPU, then the above code suffuces and no changes need to be made. However, there are important changes required for when we want to use a GPU. This is best showcased using code:

1. **Example: Save on the GPU and then load the model onto the CPU**

```python
import torch
import torch.nn as nn

device = torch.device("cuda")
model.to(device)

torch.save(model_state_dict(), PATH)

# ... load in another file or later on ...
device = torch.device("cpu")
model = Model(*args, **kwargs)

model.load_state_dict(torch.load(PATH, map_location = device))
```

2. **Example: Save on the GPU and then load on the GPU**

```python
import torch
import torch.nn as nn

device = torch.device("cuda")
model.to(device)

torch.save(model_state_dict(), PATH)

# ... load in another file or later on ...
device = torch.device("cuda")
model = Model(*args, **kwargs)

model.load_state_dict(torch.load(PATH))
model.to(device)
```

3. **Example: Save on the CPU and then load the model onto the GPU**

```python
import torch
import torch.nn as nn

torch.save(model_state_dict(), PATH)

# ... load in another file or later on ...
device = torch.device("cuda")
model = Model(*args, **kwargs)

model.load_state_dict(torch.load(PATH, map_location = "cuda:0"))
model.to(device)
```

---

The notebook for these notes can be found here: [PyTorch_Saving_Models.ipynb](https://github.com/user-attachments/files/23314805/PyTorch_Saving_Models.ipynb)