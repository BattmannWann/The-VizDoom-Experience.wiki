# Multi-Layer NN

The following will be an implementation of a feed forward multi-classification neural network, trained on the MNIST data for 
digit classification. In other words, it will take in an image, and classify what number the image potrays. 

Our implementation will be designed as follows:

- **DataLoader**: Used to load in our dataset
- **Transformation**: Apply a transformation to the dataset
- **Multilayer Nerual Network**: Fully implemented, subclassing `nn.Module`, with inputs, hidden layers, and classifications. Activation functions are key here
  
- **Loss and Optimiser**: Key stage after developing the model class
- **Training Loop**: After defining the loss and optimisation method, the model can be trained, using *batch training*
- **Model Evaluation**: Done after the model has been trained to see how well it performs on unseen data. An integral part to this is that there is NO further learning and gradient computation. If the model underperforms, then it needs to be trained further or again. 
- **GPU Support**: Whole codebase will be designed to run on a GPU



```python
import torch
import torch.nn as nn
import torchvision #this provides the datasets themselves
import torchvision.transforms as transforms

import matplotlib.pyplot as plt

#device configuration (i.e. using GPU or not)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

#hyperparameters
input_size = 784 #since image sixes are 28x28
hidden_size = 100 #could be different sizes

num_classes = 10 #10 different classes; digits from 0-9
num_epochs = 20 #vary this number depending on how long you want the model to train for

batch_size = 100
learning_rate = 0.001

#MNIST
#Root dictates where it will be stored, train denotes this is out training data, download will download the dataset if it hasn't been already
train_dataset = torchvision.datasets.MNIST(root = "./data", train = True, transform = transforms.ToTensor(), download = True)

test_dataset = torchvision.datasets.MNIST(root = "./data", train = False, transform = transforms.ToTensor())

#Shuffle is good for training and doesn't matter for evaluation
train_loader = torch.utils.data.DataLoader(dataset = train_dataset, batch_size = batch_size, shuffle = True)
test_loader = torch.utils.data.DataLoader(dataset = test_dataset, batch_size = batch_size, shuffle = False)

examples = iter(train_loader)
samples, labels = next(examples)

#Below displays the dataset images
# for i in range(6):
#     plt.subplot(2,3, i+1)
#     plt.imshow(samples[i][0], cmap = 'grey')
#     plt.show()

class NeuralNet(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes):

        super(NeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_size, num_classes)
        

    def forward(self, x):

        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)

        return out


model = NeuralNet(input_size, hidden_size, num_classes).to(device)

#Loss and optimiser
criterion = nn.CrossEntropyLoss() #applies softmax for us
optimiser = torch.optim.Adam(model.parameters(), lr = learning_rate)

#training loop
n_total_steps = len(train_loader)

for epoch in range(num_epochs):

    for i, (images, labels) in enumerate(train_loader):

        #Will 1st want to reshape the data. Originally it has size 100, 1, 28, 28
        # Input size is 784, thus we want the shape 100, 784
        images = images.reshape(-1, 28*28).to(device) #-1 automatically finds the first dimension (in this case, or whatever dimension) for us
        labels = labels.to(device)

        #forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        #backward pass
        optimiser.zero_grad() #empties the values in the grad attribute
        loss.backward()

        optimiser.step()

        if (i+1) % 100 == 0: #after every 100th step
            print(f"Epoch: {epoch+1} / {num_epochs}, Step: {i+1}/{n_total_steps}, Loss: {loss.item():.4f}\n\n")



#testing and evaluation
with torch.no_grad():

    n_correct = 0
    n_samples = 0

    for images, labels in test_loader:

        images = images.reshape(-1, 28*28).to(device) 
        labels = labels.to(device)

        outputs = model(images) #This model is now trained

        #max returns value and index, but we want the index for class label
        _, predictions = torch.max(outputs, 1)

        n_samples += labels.shape[0] #give us the number of samples in the current batch; should be 100
        n_correct += (predictions == labels).sum().item() #i.e. how many predictions were correct

    accuracy = 100.0 * n_correct / n_samples
    print(f"Accuracy: {accuracy}")
```

    cuda
    Epoch: 1 / 20, Step: 100/600, Loss: 0.5562
    
    
    Epoch: 1 / 20, Step: 200/600, Loss: 0.3742
    
    
    Epoch: 1 / 20, Step: 300/600, Loss: 0.2301
    
    
    Epoch: 1 / 20, Step: 400/600, Loss: 0.2925
    
    
    Epoch: 1 / 20, Step: 500/600, Loss: 0.1938
    
    
    Epoch: 1 / 20, Step: 600/600, Loss: 0.1507
    
    
    Epoch: 2 / 20, Step: 100/600, Loss: 0.1809
    
    
    Epoch: 2 / 20, Step: 200/600, Loss: 0.1713
    
    
    Epoch: 2 / 20, Step: 300/600, Loss: 0.1283
    
    
    Epoch: 2 / 20, Step: 400/600, Loss: 0.1553
    
    
    Epoch: 2 / 20, Step: 500/600, Loss: 0.1279
    
    
    Epoch: 2 / 20, Step: 600/600, Loss: 0.2107
    
    
    Epoch: 3 / 20, Step: 100/600, Loss: 0.1220
    
    
    Epoch: 3 / 20, Step: 200/600, Loss: 0.2097
    
    
    Epoch: 3 / 20, Step: 300/600, Loss: 0.1492
    
    
    Epoch: 3 / 20, Step: 400/600, Loss: 0.1594
    
    
    Epoch: 3 / 20, Step: 500/600, Loss: 0.1272
    
    
    Epoch: 3 / 20, Step: 600/600, Loss: 0.1915
    
    
    Epoch: 4 / 20, Step: 100/600, Loss: 0.0691
    
    
    Epoch: 4 / 20, Step: 200/600, Loss: 0.1126
    
    
    Epoch: 4 / 20, Step: 300/600, Loss: 0.0471
    
    
    Epoch: 4 / 20, Step: 400/600, Loss: 0.2034
    
    
    Epoch: 4 / 20, Step: 500/600, Loss: 0.0780
    
    
    Epoch: 4 / 20, Step: 600/600, Loss: 0.0720
    
    
    Epoch: 5 / 20, Step: 100/600, Loss: 0.0473
    
    
    Epoch: 5 / 20, Step: 200/600, Loss: 0.0687
    
    
    Epoch: 5 / 20, Step: 300/600, Loss: 0.1010
    
    
    Epoch: 5 / 20, Step: 400/600, Loss: 0.0437
    
    
    Epoch: 5 / 20, Step: 500/600, Loss: 0.0991
    
    
    Epoch: 5 / 20, Step: 600/600, Loss: 0.0336
    
    
    Epoch: 6 / 20, Step: 100/600, Loss: 0.1180
    
    
    Epoch: 6 / 20, Step: 200/600, Loss: 0.0212
    
    
    Epoch: 6 / 20, Step: 300/600, Loss: 0.1322
    
    
    Epoch: 6 / 20, Step: 400/600, Loss: 0.0849
    
    
    Epoch: 6 / 20, Step: 500/600, Loss: 0.0867
    
    
    Epoch: 6 / 20, Step: 600/600, Loss: 0.0946
    
    
    Epoch: 7 / 20, Step: 100/600, Loss: 0.0251
    
    
    Epoch: 7 / 20, Step: 200/600, Loss: 0.0365
    
    
    Epoch: 7 / 20, Step: 300/600, Loss: 0.0724
    
    
    Epoch: 7 / 20, Step: 400/600, Loss: 0.1691
    
    
    Epoch: 7 / 20, Step: 500/600, Loss: 0.0296
    
    
    Epoch: 7 / 20, Step: 600/600, Loss: 0.0462
    
    
    Epoch: 8 / 20, Step: 100/600, Loss: 0.0383
    
    
    Epoch: 8 / 20, Step: 200/600, Loss: 0.0487
    
    
    Epoch: 8 / 20, Step: 300/600, Loss: 0.0373
    
    
    Epoch: 8 / 20, Step: 400/600, Loss: 0.0550
    
    
    Epoch: 8 / 20, Step: 500/600, Loss: 0.0521
    
    
    Epoch: 8 / 20, Step: 600/600, Loss: 0.0579
    
    
    Epoch: 9 / 20, Step: 100/600, Loss: 0.0272
    
    
    Epoch: 9 / 20, Step: 200/600, Loss: 0.1051
    
    
    Epoch: 9 / 20, Step: 300/600, Loss: 0.0126
    
    
    Epoch: 9 / 20, Step: 400/600, Loss: 0.0418
    
    
    Epoch: 9 / 20, Step: 500/600, Loss: 0.0418
    
    
    Epoch: 9 / 20, Step: 600/600, Loss: 0.0613
    
    
    Epoch: 10 / 20, Step: 100/600, Loss: 0.0236
    
    
    Epoch: 10 / 20, Step: 200/600, Loss: 0.0778
    
    
    Epoch: 10 / 20, Step: 300/600, Loss: 0.0513
    
    
    Epoch: 10 / 20, Step: 400/600, Loss: 0.0849
    
    
    Epoch: 10 / 20, Step: 500/600, Loss: 0.1006
    
    
    Epoch: 10 / 20, Step: 600/600, Loss: 0.0262
    
    
    Epoch: 11 / 20, Step: 100/600, Loss: 0.0097
    
    
    Epoch: 11 / 20, Step: 200/600, Loss: 0.0411
    
    
    Epoch: 11 / 20, Step: 300/600, Loss: 0.0616
    
    
    Epoch: 11 / 20, Step: 400/600, Loss: 0.0985
    
    
    Epoch: 11 / 20, Step: 500/600, Loss: 0.0618
    
    
    Epoch: 11 / 20, Step: 600/600, Loss: 0.0660
    
    
    Epoch: 12 / 20, Step: 100/600, Loss: 0.0435
    
    
    Epoch: 12 / 20, Step: 200/600, Loss: 0.0252
    
    
    Epoch: 12 / 20, Step: 300/600, Loss: 0.0086
    
    
    Epoch: 12 / 20, Step: 400/600, Loss: 0.0727
    
    
    Epoch: 12 / 20, Step: 500/600, Loss: 0.0074
    
    
    Epoch: 12 / 20, Step: 600/600, Loss: 0.0586
    
    
    Epoch: 13 / 20, Step: 100/600, Loss: 0.0428
    
    
    Epoch: 13 / 20, Step: 200/600, Loss: 0.0356
    
    
    Epoch: 13 / 20, Step: 300/600, Loss: 0.0243
    
    
    Epoch: 13 / 20, Step: 400/600, Loss: 0.0224
    
    
    Epoch: 13 / 20, Step: 500/600, Loss: 0.0274
    
    
    Epoch: 13 / 20, Step: 600/600, Loss: 0.1443
    
    
    Epoch: 14 / 20, Step: 100/600, Loss: 0.0069
    
    
    Epoch: 14 / 20, Step: 200/600, Loss: 0.0477
    
    
    Epoch: 14 / 20, Step: 300/600, Loss: 0.0152
    
    
    Epoch: 14 / 20, Step: 400/600, Loss: 0.0597
    
    
    Epoch: 14 / 20, Step: 500/600, Loss: 0.0342
    
    
    Epoch: 14 / 20, Step: 600/600, Loss: 0.0167
    
    
    Epoch: 15 / 20, Step: 100/600, Loss: 0.0054
    
    
    Epoch: 15 / 20, Step: 200/600, Loss: 0.0169
    
    
    Epoch: 15 / 20, Step: 300/600, Loss: 0.0198
    
    
    Epoch: 15 / 20, Step: 400/600, Loss: 0.0131
    
    
    Epoch: 15 / 20, Step: 500/600, Loss: 0.0171
    
    
    Epoch: 15 / 20, Step: 600/600, Loss: 0.0089
    
    
    Epoch: 16 / 20, Step: 100/600, Loss: 0.0150
    
    
    Epoch: 16 / 20, Step: 200/600, Loss: 0.0215
    
    
    Epoch: 16 / 20, Step: 300/600, Loss: 0.0110
    
    
    Epoch: 16 / 20, Step: 400/600, Loss: 0.0109
    
    
    Epoch: 16 / 20, Step: 500/600, Loss: 0.0255
    
    
    Epoch: 16 / 20, Step: 600/600, Loss: 0.0054
    
    
    Epoch: 17 / 20, Step: 100/600, Loss: 0.0161
    
    
    Epoch: 17 / 20, Step: 200/600, Loss: 0.0184
    
    
    Epoch: 17 / 20, Step: 300/600, Loss: 0.0108
    
    
    Epoch: 17 / 20, Step: 400/600, Loss: 0.0532
    
    
    Epoch: 17 / 20, Step: 500/600, Loss: 0.0377
    
    
    Epoch: 17 / 20, Step: 600/600, Loss: 0.0554
    
    
    Epoch: 18 / 20, Step: 100/600, Loss: 0.0049
    
    
    Epoch: 18 / 20, Step: 200/600, Loss: 0.0080
    
    
    Epoch: 18 / 20, Step: 300/600, Loss: 0.0159
    
    
    Epoch: 18 / 20, Step: 400/600, Loss: 0.0076
    
    
    Epoch: 18 / 20, Step: 500/600, Loss: 0.0149
    
    
    Epoch: 18 / 20, Step: 600/600, Loss: 0.0177
    
    
    Epoch: 19 / 20, Step: 100/600, Loss: 0.0127
    
    
    Epoch: 19 / 20, Step: 200/600, Loss: 0.0168
    
    
    Epoch: 19 / 20, Step: 300/600, Loss: 0.0067
    
    
    Epoch: 19 / 20, Step: 400/600, Loss: 0.0023
    
    
    Epoch: 19 / 20, Step: 500/600, Loss: 0.0193
    
    
    Epoch: 19 / 20, Step: 600/600, Loss: 0.0083
    
    
    Epoch: 20 / 20, Step: 100/600, Loss: 0.0018
    
    
    Epoch: 20 / 20, Step: 200/600, Loss: 0.0053
    
    
    Epoch: 20 / 20, Step: 300/600, Loss: 0.0096
    
    
    Epoch: 20 / 20, Step: 400/600, Loss: 0.0031
    
    
    Epoch: 20 / 20, Step: 500/600, Loss: 0.0168
    
    
    Epoch: 20 / 20, Step: 600/600, Loss: 0.0037
    
    
    Accuracy: 97.61
    
--- 

The notebook for this can be found here: [Multi_Layer_NN_Digit_Classification.ipynb](https://github.com/user-attachments/files/23308619/Multi_Layer_NN_Digit_Classification.ipynb)


