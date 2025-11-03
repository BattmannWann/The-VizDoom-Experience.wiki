# Using PyTorch Datsets and Dataloader

## Considerations

Often it seems convenient to load in and process ALL of the data. This would be configured as follows, for example:

```python
data = numpy.loadtxt("some_file.csv")

#training loop
for epoch in range(1000):

    x,y = data
```

This is the process of:
- Loading in data
- Using a training loop that iterates over a number of epochs (1000 in this case)
- Then, optimise a model based on the whole dataset

This approach could be very time consuming if we are doing gradient calculations on the whole training data. 

***Instead***, a better approach for large datasets would be to divide the samples into, what are called, smaller **batches**. The training loop for this scenario would look like follows:

```python
#loop over all epochs
for epoch in range(1000):

    #loop over every batch
    for i in range(total_batches):

        x_batch, y_batch = ... #batch samples, in which we use to do the optimisation, based ONLY on these batches
```

Using the built in classes Dataset and DataLoader means that PyTorch can do the batch calculations and iterations for us. Before defining these classes, it is importand to understand the following definitions:

- **Epoch**: This equates to 1 forward and backward pass of ALL training samples
- **Batch Size**: This is the number of training samples in one forward and backward pass
- **Number of Iterations**: This equates to the number of passes, where each pass uses `batch_size` number of samples
    - E.g. if we had `100 samples`, and a `batch_size = 20` this means (100/20) 5 iterations per epoch

--- 
## Dataset and DataLoader Classes in Code

These are vital if we want to create and work with our own custom defined datasets. First, we will start with an abstract class that inherits Dataset, highlighting what is needed, and then some examples.


```python
#Abstract datset class
import torch
from torch.utils.data import Dataset, DataLoader

class Somedataset(Dataset):

    def __init__(self):
        #load some data
        pass

    def __getitem__(self, index):
        #allows for indexing the dataset, i.e. dataset[0]
        pass

    def __len__(self):
        #allow the calling of len(dataset)
        pass
```

### Wine Dataset Example


```python
#Imports 
import torch
import torchvision
from torch.utils.data import Dataset, DataLoader

import numpy as np
import math

class WineDataset(Dataset):

    def __init__(self):
        #load the wine data from wine.csv
        dataset = np.loadtxt("wine.csv", delimiter = ",", dtype = np.float32, skiprows = 1) #as we want to ignore our headers

        self.x = torch.from_numpy(dataset[:, 1:]) #all rows (samples), and then all columns excluding the headers
        self.y = torch.from_numpy(dataset[:, [0]]) #all rows but only the first column; this gives us the size (n_samples x 1)

        self.n_samples = dataset.shape[0]

    def __getitem__(self, index):
        #allows for indexing the dataset, i.e. dataset[0]
        return self.x[index], self.y[index]

    def __len__(self):
        #allow the calling of len(dataset)
        return self.n_samples

# if __name__ == "__main__":

dataset = WineDataset()
#print(dataset[0])

#Shuffle means that there is a random permutation of indicies used
#num_workers decides how many subprocesses to use. When using this on windows, we MUST protect our main entry point such that
#the subprocesses can be correctly identified and our start point easily pointed to. We need to wrap our code in a if __name__ == "__main__":
#and sometimes need to define the code in a .py file and import this for it to work in a jupyter notebook. For now, will leave this 0.
#For more info, see [1]

dataloader = DataLoader(dataset = dataset, batch_size = 4, shuffle = True, num_workers = 0)

#Can obtain an item like this: or by iterating over it
dataiter = iter(dataloader)
data = next(iter(dataiter))

features, labels = data
print(features, labels)
print(f"\n\n")

#Dummy training loop for example of iteration
num_epochs = 2
total_samples = len(dataset)

n_iterations = math.ceil(total_samples / 4) #4 = batch size, ceil for a whole number
print(f"Total samples are then: {total_samples}, with {n_iterations} iterations. \n\n")

for epoch in range(num_epochs):
    for i, (inputs, labels) in enumerate(dataloader):

        if (i+1) % 5 == 0:
            print(f"Epoch: {epoch+1}/{num_epochs}, step = {i+1}/{n_iterations}, Inputs: {inputs.shape}")
```

    tensor([[1.3710e+01, 1.8600e+00, 2.3600e+00, 1.6600e+01, 1.0100e+02, 2.6100e+00,
             2.8800e+00, 2.7000e-01, 1.6900e+00, 3.8000e+00, 1.1100e+00, 4.0000e+00,
             1.0350e+03],
            [1.4300e+01, 1.9200e+00, 2.7200e+00, 2.0000e+01, 1.2000e+02, 2.8000e+00,
             3.1400e+00, 3.3000e-01, 1.9700e+00, 6.2000e+00, 1.0700e+00, 2.6500e+00,
             1.2800e+03],
            [1.2080e+01, 1.1300e+00, 2.5100e+00, 2.4000e+01, 7.8000e+01, 2.0000e+00,
             1.5800e+00, 4.0000e-01, 1.4000e+00, 2.2000e+00, 1.3100e+00, 2.7200e+00,
             6.3000e+02],
            [1.2670e+01, 9.8000e-01, 2.2400e+00, 1.8000e+01, 9.9000e+01, 2.2000e+00,
             1.9400e+00, 3.0000e-01, 1.4600e+00, 2.6200e+00, 1.2300e+00, 3.1600e+00,
             4.5000e+02]]) tensor([[1.],
            [1.],
            [2.],
            [2.]])
    
    
    
    Total samples are then: 178, with 45 iterations. 
    
    
    Epoch: 1/2, step = 5/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 10/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 15/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 20/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 25/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 30/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 35/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 40/45, Inputs: torch.Size([4, 13])
    Epoch: 1/2, step = 45/45, Inputs: torch.Size([2, 13])
    Epoch: 2/2, step = 5/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 10/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 15/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 20/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 25/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 30/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 35/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 40/45, Inputs: torch.Size([4, 13])
    Epoch: 2/2, step = 45/45, Inputs: torch.Size([2, 13])
    

---
## Dataset Transforms

On creation, datasets can be *transformed* into another type. Transforms can be applied to PIL images, tensors, ndarrays, or custom data (for a more complete list, consult the official [PyTorch documentation](https://docs.pytorch.org/vision/0.8/transforms.html)).

We can see an example using an altered `WineDataset` class. Here, there is an option to pass in a transform where the data is converted into another type when an item is to be retrieved from the dataset (e.g. on indexing). To demonstrate this, custom transforms have been created:


```python
class WineDataset(Dataset):

    def __init__(self, transform = None):

        dataset = np.loadtxt("wine.csv", delimiter = ",", dtype = np.float32, skiprows = 1) 
        self.n_samples = dataset.shape[0]

        self.x = dataset[:, 1:] 
        self.y = dataset[:, [0]]

        self.transform = transform


    def __getitem__(self, index):
        
        sample = self.x[index], self.y[index]

        if self.transform is not None:
            return self.transform(sample)

        else:
            return sample

    def __len__(self):
        return self.n_samples
```


```python
class ToTensor:

    #makes it callable
    def __call__(self, sample):
        inputs, targets = sample
        return torch.from_numpy(inputs), torch.from_numpy(targets)

dataset = WineDataset(transform = ToTensor()) # we either add ToTensor in here, None, or keep it blank for implicit None
#dataset = WineDataset(transform = None)
first_data = dataset[0]

features, labels = first_data
print(type(features), type(labels))
```

    <class 'torch.Tensor'> <class 'torch.Tensor'>
    


```python
class MulTransform:

    def __init__(self, factor):
        self.factor = factor

    def __call__(self, sample):
        inputs, target = sample
        inputs = self.factor * inputs

        return inputs, target
```


```python
#Example of a composed transform, i.e. multiple transforms in one go
composed = torchvision.transforms.Compose([ToTensor(), MulTransform(2)])
dataset_composed = WineDataset(transform = composed)

data = dataset_composed[0]

features_composed, labels_composed = data
#print(type(features_composed), type(labels_composed))

#compare between torch above and torch and mul here:
print(f"The torch tensor before multiplication is: \n\n{features}. \n\nAfter multiplication it is: \n\n{features_composed}")
```

    The torch tensor before multiplication is: 
    
    tensor([1.4230e+01, 1.7100e+00, 2.4300e+00, 1.5600e+01, 1.2700e+02, 2.8000e+00,
            3.0600e+00, 2.8000e-01, 2.2900e+00, 5.6400e+00, 1.0400e+00, 3.9200e+00,
            1.0650e+03]). 
    
    After multiplication it is: 
    
    tensor([2.8460e+01, 3.4200e+00, 4.8600e+00, 3.1200e+01, 2.5400e+02, 5.6000e+00,
            6.1200e+00, 5.6000e-01, 4.5800e+00, 1.1280e+01, 2.0800e+00, 7.8400e+00,
            2.1300e+03])
    

---
### Additional Points

[1]: `num_workers` argument in `DataLoader` on windows is problematic and often doesn't work with a value greater than 0. See: [Moving to a different file solution](https://stackoverflow.com/questions/47313732/jupyter-notebook-never-finishes-processing-using-multiprocessing-python-3) and [Wrapping code in an if main clause](https://discuss.pytorch.org/t/errors-when-using-num-workers-0-in-dataloader/97564)

---

The notebook can be found here: [Pytorch_Datasets_Dataloader.ipynb](https://github.com/user-attachments/files/23308516/Pytorch_Datasets_Dataloader.ipynb)