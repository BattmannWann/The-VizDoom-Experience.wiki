## Introduction

Under this section, you will find a series of notes detailing specifics used during the development of this project. 

In the beginning objectives of this project, the focus was to develop and train AI models from scratch using PyTorch. However, due to the maturity of current reinforcement learning (RL) frameworks and libraries, and in interests of time due to the small project timeframe, this was instead swapped out for the Stable Baselines 3 RL Framework, a wrapper of the Gymnasium RL framework which provides well-tested, ready to use baseline models, offering a wide variety of algorithmic implementations. All this framework provides are the abstract tools for training and implementing AI models. Thus, all written and developed code in this project, apart from the basic implementations provided for the PPO algorithm, are original pieces of work by Rhys Stewart. 

However, it is important to understand that the majority of these frameworks were written and developed using the PyTorch library, meaning that custom made classes and amendments require comprehension of the PyTorch library to implement them. Thus, inclusion of these notes are crucial and provides an easy transition for future development. 

---

## PyTorch

These notes serve as an overall documentation in understanding all main aspects of the library; from simple scripts to full model training.

***Important Note***: Most of the notes created under the *PyTorch* section have been consequence of following the online YouTube tutorial by [Patrick Loeber](https://youtu.be/c36lUUr864M?si=XH-7sv1GbEspWgdP). Thus, all credits and rights go to Patrick Loeber for the PyTorch content unless explicitly stated otherwise. 

---

## Doom Map Making

This project develops custom scenarios for testing and training model performance. Rather than using pre-defined environment scenarios created by the ViZDoom project, custom environments were created to truly understand and train models on a unique instance, ensuring that there were no unfair advantages provided through possible hidden mechanisms. 

This section provides a brief overview of what is required to create a Doom map and provides useful links to resources to aid development. Relevant to this project are ACS scripting and UltimateDoomBuilder, but other resources are provided. 

---

## Proximal Policy Optimisation (PPO)

This is the algorithm used for training the model. This is a very well researched and documented algorithm which shows very strong performance and a reliable method for model training. Links to resources on understanding how this algorithm works, suitable hyperparameter configurations, and the research paper which first introduced this algorithm have been provided in this section. 

---
