# Convolutional Neural Networks (CNNs)

These are similar to regular neural networks, in which they are comprised on neurons that have learnable weights and biases. The main difference is that **CNNs mainly work on image data** and apply what are known as convolutional filters. 

A typical CNN network looks like the following:

<img width="671" height="326" alt="CNN_architecture" src="https://github.com/user-attachments/assets/68bf7374-d67b-46a6-a901-e8311c854a22" />

1. We take in an input image
2. The image passes through several convolutional layers and, optionally, activations functions
3. This is followed by pooling layers, which are used to automatically learn features from the images
4. At the end, we have one or more fully connected layers for the actual classification task

## Convolution Layers
<img width="722" height="551" alt="Convolutional_Layer" src="https://github.com/user-attachments/assets/02e48c03-f05f-4039-b09e-bc7a7048b37a" />
<img width="563" height="255" alt="Convolutional_Layer_2" src="https://github.com/user-attachments/assets/5f705628-0f59-463a-9ce3-828b893562f4" />

These work by applying a **filter kernel** to an image. The output value is computed by multiplying and summing up all the values, and then write the value to the output image. The filter is then slid to the next position in the image, and the steps are repeated again until the filter has been slid over the entire image. 

After this transform, the resultant image is often a smaller or different size to the orignal. To obtain the right size is a matter of hyperparameter tuning. 

## Pooling Layers

<img width="779" height="520" alt="Max_Pooling" src="https://github.com/user-attachments/assets/6d70fea4-7c07-40f0-ac32-a524f4fce903" />

Max pooling is used to **downsample an image** by applying a maximum filter to subregions. In the above example, we have a filter of size $2$ x $2$, which means we compare the $2$ x $2$ regions in the original image, and take the maximum of each. For example, in the red region this is a case of $max(12, 20, 8, 12) = 20$ and so on so forth until every $2$ x $2$ region has been considered. In effect, max pooling then reduces the computational cost through reducing the size of the given image, and thus reducing the number of parameters that has to be considered and learned by the model. Additionallty, this approach helps to avoid overfitting (too much confidence in classification) by providing an abstracted form of the input.


---
## Code Example Implementation

The following code is of a CNN using the CIFAR-10 dataset, a dataset consisting of 60,000 32x32 colour images in 10 classes, with 6000 images per class. This total number is split up into 50,000 training images and 10,000 test images. 

Implementing this means that the dataset is divided into five training batches and one test batch, each with 10,000 images. The test batch contains exactly 1000 randomly selected images from each class, and the training batches contain the remaining images in random order (however, some training batches may contain more images from one class to another). Between them, the training batches contain exactly 5000 images from each class. 

The resulting CNN is a multi-classification CNN. We can use the following diagram for implementation details:

<img width="851" height="414" alt="CNN_architecture_in_Detail" src="https://github.com/user-attachments/assets/36e02f7e-9773-44df-ad6f-df7ffdc66daa" />

<img width="687" height="546" alt="Convolutional_Layer_Example" src="https://github.com/user-attachments/assets/a0f534b1-11d8-43e4-bb29-2ed03e5cf629" />

Where:

- W = width
- F = filter size
- P = padding
- S = Stride


```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
import numpy as np

#Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Hyperparameters
num_epochs = 4
batch_size = 4
learning_rate = 0.001

#The dataset contains PILImage images of range [0,1]
#We want to transform these to Tesnors of normalised range instead [-1, 1]
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

train_dataset = torchvision.datasets.CIFAR10(root = "./data", train = True, download = True, transform = transform)
test_dataset = torchvision.datasets.CIFAR10(root = "./data", train = False, download = True, transform = transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size = batch_size, shuffle = False)

classes = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


#CNN implementation

class ConvNet(nn.Module):

    def __init__(self):
        super(ConvNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels = 3, out_channels = 6, kernel_size = 5) #channel size is three as we have colour images
        self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2) #derived from our image of a 2x2 kernel, where stride shifts 2 pixels to the right

        self.conv2 = nn.Conv2d(in_channels = 6, out_channels = 16, kernel_size = 5) #in_channels = 6 as the out_channels from the first layer was 6
        
        self.fc1 = nn.Linear(in_features = 16*5*5, out_features = 120) #Resultant from the conv, pool, and then conv, we get [4, 16, 5, 5]
        self.fc2 = nn.Linear(in_features = 120, out_features = 84)
        self.fc3 = nn.Linear(84, 10) #10 different classes...

    def forward(self, x):

        x = self.pool(F.relu(self.conv1(x))) #activtion function doesn't change the size
        x = self.pool(F.relu(self.conv2(x))) #activtion function doesn't change the size

        x = x.view(-1, 16*5*5) #flattened tensor
        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x

model = ConvNet().to(device)


#Loss and optimiser

criterion = nn.CrossEntropyLoss()
optimiser = torch.optim.SGD(model.parameters(), lr = learning_rate)


#Training Loop

n_total_steps = len(train_loader)

for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):

        #Original shape is: [4, 3, 32, 32] = 4, 3, 1024
        #input_layer: 3 input channels, 6 output channels, 5 kernel size

        images = images.to(device)
        labels = labels.to(device)


        #Forward Pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        #Backward Pass
        optimiser.zero_grad()
        loss.backward()
        
        #Update weights/optimise
        optimiser.step()

        if (i+1) % 2000 == 0:

            print(f"Epoch: [{epoch+1}/{num_epochs}], Step: [{i+1}/{n_total_steps}], Loss: {loss.item():.4f}")

print("Training has finished!")

#Evaluation and testing
with torch.no_grad():

    n_correct = 0
    n_samples = 0

    n_class_correct = [0 for i in range(10)]
    n_class_samples = [0 for i in range(10)]

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item()


        for i in range(batch_size):

            label = labels[i]
            pred = predicted[i]

            if (label == pred):
                n_class_correct[label] += 1

            n_class_samples[label] +=1

    accuracy = 100.0 * n_correct / n_samples
    print(f"Accuracy of the network: {accuracy} %")

    for i in range(10):
        
        acc = 100.0 * n_class_correct[i] / n_class_samples[i]
        print(f"Accuracy of {classes[i]}: {acc} %")
    

#(W-F + 2P)/S + 1 = (32-5 + 0)/1 + 1 = 28       
```

    Epoch: [1/4], Step: [2000/12500], Loss: 2.3059
    Epoch: [1/4], Step: [4000/12500], Loss: 2.3202
    Epoch: [1/4], Step: [6000/12500], Loss: 2.2940
    Epoch: [1/4], Step: [8000/12500], Loss: 2.2728
    Epoch: [1/4], Step: [10000/12500], Loss: 2.2132
    Epoch: [1/4], Step: [12000/12500], Loss: 2.3881
    Epoch: [2/4], Step: [2000/12500], Loss: 1.6949
    Epoch: [2/4], Step: [4000/12500], Loss: 2.2523
    Epoch: [2/4], Step: [6000/12500], Loss: 1.7533
    Epoch: [2/4], Step: [8000/12500], Loss: 1.6921
    Epoch: [2/4], Step: [10000/12500], Loss: 1.6155
    Epoch: [2/4], Step: [12000/12500], Loss: 1.5442
    Epoch: [3/4], Step: [2000/12500], Loss: 1.5454
    Epoch: [3/4], Step: [4000/12500], Loss: 1.4165
    Epoch: [3/4], Step: [6000/12500], Loss: 1.2716
    Epoch: [3/4], Step: [8000/12500], Loss: 2.4989
    Epoch: [3/4], Step: [10000/12500], Loss: 2.2674
    Epoch: [3/4], Step: [12000/12500], Loss: 1.3598
    Epoch: [4/4], Step: [2000/12500], Loss: 1.3415
    Epoch: [4/4], Step: [4000/12500], Loss: 2.9027
    Epoch: [4/4], Step: [6000/12500], Loss: 2.6251
    Epoch: [4/4], Step: [8000/12500], Loss: 1.5642
    Epoch: [4/4], Step: [10000/12500], Loss: 2.1622
    Epoch: [4/4], Step: [12000/12500], Loss: 2.9314
    Training has finished!
    Accuracy of the network: 46.1 %
    Accuracy of plane: 45.8 %
    Accuracy of car: 75.7 %
    Accuracy of bird: 26.1 %
    Accuracy of cat: 29.5 %
    Accuracy of deer: 29.7 %
    Accuracy of dog: 38.6 %
    Accuracy of frog: 66.3 %
    Accuracy of horse: 60.9 %
    Accuracy of ship: 55.5 %
    Accuracy of truck: 32.9 %
    
---

This notebook can be found here: [Convolutional_Neural_Nets.ipynb](https://github.com/user-attachments/files/23308593/Convolutional_Neural_Nets.ipynb)
