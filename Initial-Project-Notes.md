# Notes on the Project for Creating a "ViZDoom Visual Learning Environment"

<img width="400" height="100" alt="image" src="https://github.com/user-attachments/assets/698ac60f-afa5-4d41-94eb-265f32ae5551" align-text = "center" /> <br>
*Image credit to [ViZDOOM](https://vizdoom.cs.put.edu.pl/)* <br><br>

This compilation of notes serves as research and as a simple baseline for project development. This is NOT going to be the final product. Information about this can be found through the [Product Specification]() as a formal product definition.

<br>

## Project Description

This project was proposed and supervised by [Dr. Gerardo Aragon Camarasa](https://www.gla.ac.uk/schools/computing/staff/gerardoaragoncamarasa/#/)

A key difficulty in developing CNN based computer vision systems is managing how to test and train visual systems. When a new visual processing strategy is being developed, testing this effectively is extremely challenging: often standard image tests, such as classifying image datasets, fail to test key innovations effectively.

In psychology research, any new visual processing strategy that affords an additional visual processing performance improvement, say 3%, is considered to be a worthwhile mechanism to study. Accordingly, designing effective test strategies which can evaluate subtle visual processing improvements has become a significant challenge in evaluating visual processing innovations effectively.

This project proposes to tackle the issue of effective evaluation of visual processing algorithms and systems within the ViZDoom environment. [ViZDoom](http://vizdoom.cs.put.edu.pl/) has been designed to allow vision researchers to construct visual spaces/tasks and navigate these, within the context of the classic computer game Doom.

This project aims to develop a vision system evaluation suite within a ViZDoom environment supporting a range of game playing scenarios relevant to evaluating specific visual characteristics such as recognition, hand-eye interaction, egomotion estimation, to name a few. Therefore, it will be necessary to both develop the ViZDoom test scenario and also a vision system capable of undertaking a range of visual processing tasks required to evaluate the implemented ViZDoom scenario. If an alternative improved visual game playing environment is identified, this would be an acceptable alternative to ViZDoom.

---

<br>

## Project Description Broken Down

This project will deal with training Convolutional Neural Networks (CNNs) to test AI vision techniques. However, this is NOT the sole focus, where the project aims to achieve the following:

>1. **Design test scenarios/environments where small improvements in vision systems can be clearly measured**
>
>2. **Build or adapt a vision system that can interact with that environment** 
>
>3. **Evaluate whether the system (or another's) shows measurable improvements on visual processing tasks** 


<br>

Each of these can now be broken down into sections:

<br>


## 1. Develop the ViZDoom Test Scenarios (The Evaluation Suite)

This part requires making simple, focused scenarios to test **one specific visual skill at a time**. The goal is to create a controlled experiment and as such the levels must be designed in this way. 

In previous projects, the examples given in the project description have already been evaluated, to an extent, using the game scenarios that have been provided by ViZDoom. Below will expand on the examples given in the project description, and then provide other cases that could be tested:


### Project Examples

- **Testing Recognition**: 

    - **The Task**: "Find the Cacodemon" 
    
        <img width="183" height="213" alt="Cacodemon" src="https://github.com/user-attachments/assets/71dbbe06-d095-4240-8b46-21e11f15c571" />

        *Image credit to the [Official Fandom DOOM Wiki](https://doom.fandom.com/wiki/Cacodemon/Doom) added by user [XZippy](https://doom.fandom.com/wiki/User:XZippy)*

    - **The Scenario**: The room is filled with various enemies/monsters from the game. Some being visually similar (such as the Pain Elemental, which is also a floating sphere; see below), and some being very different. The aim would be for the model to correctly identify the Cacodemon from all of the other enemies, and attack only that one.

    <img width="300" height="300" alt="Pain Elemental" src="https://github.com/user-attachments/assets/c68dbe5b-2109-4b9b-8bf5-a89c7b51b406" />

    *Image credit to [itch.io](https://itch.io/t/4212697/pixel-tutorial-top-down-doom-pt-4-pain-elemental) uploaded by user [imonk](https://itch.io/profile/imonk)*

    - **How This is Measurable**: Record the time it takes the model to find the Cacodemon. Positive rewards could come from finding the enemy within a certain time-frame and giving negative rewards thereafter, and also positive rewards for shooting the cacodemon and negative rewards for shooting anything else. An extension to this task could be to add visual occlusion, such as changing lighting conditions and adding other visual clutter such as items, artwork (and other sprites), etc....


    - **ViZDoom Example**: Unclear, but perhaps `deathmatch.wad` or `defend_the_center.wad` could be used as inspiration.


<br><br>


- **Testing Hand-Eye Coordination (Or Agent-Action Interaction)**: 

    - **The Task**: "Shoot the fast moving imp"

        ![Doomimpfront](https://github.com/user-attachments/assets/b9ef7c3c-58d3-4f5b-90e1-da63a9d792aa)

        *Image credit to the [Official Fandom DOOM 1993 Wiki](https://doom.fandom.com/wiki/Imp/Doom?file=Doomimpfront.gif) uploaded by user [BAtterysofroblox](https://doom.fandom.com/wiki/User:BAtterysofroblox)*

    - **The Scenario**: A simple arena that contains an Imp which moves around in a predictable pattern. The model's job here would be to shoot the Imp.

    - **How to Measure Success**: In this scenario, our metric here would involve shooting accuracy, which we'd calculate from something along the lines of (`shots_hit` / `shots_missed`). Expanding this section could involve introducing a new AI model to test for improved accuracy or making the Imp's movements unpredictable and testing how well the model performs. In this case, our positive reward is `shots_hit` and the negative reward `shots_missed`. 

    - **ViZDoom Example**: This is similar to that which has been setup in ViZDoom's [GitHub](https://github.com/Farama-Foundation/ViZDoom/tree/master/scenarios) under `basic.py` which can be used as inspiration.


<br><br>

- **Testing Egomotion Estimation (Understanding Self-Movement)**:

    - **The Task**: "Navigate through a narrow and bendy corridor"

    - **The Scenario**: This would involve designing a long, winding corridor that the model must navigate through without touching the walls. Achieving this would be a result from the creation of an AI model that can understand how its own actions affects the visual state in the game (i.e. moving left, right, turning around etc... changes what it can see)

    - **How to Measure Success**: This could be done by taking note of how long the model takes to navigate the game. How many times it collides into walls could also be taken into account, and this could be the negative reward. 

    - **VizDoom Example**: In previous research, VizDoom's `deadly_corridor.wad` was used for this. This can be found on their [GitHub](https://github.com/Farama-Foundation/ViZDoom/tree/master/scenarios)

    <div style = "text-align: center;">
        <img src = "https://github.com/user-attachments/assets/ee489528-d6fa-441b-b5d0-59feb9ab223c" alt = "Corridor Example" width = "500" height = "400">   
    </div>

*Image credit to [DOOMWADWorld](https://www.youtube.com/@DOOMWADWorld), taken from [YouTube video](https://www.youtube.com/watch?v=mZe8b_0jtOk)*

<br><br>

### Extra Examples

- **Testing Motion Prediction and Interception**: 

    This would extend simple hand-eye coordination tasks by instead testing the model's ability to **anticipate the future position of a moving enemy**.

    - **The Task**: "Shoot an enemy that is temporarily hidden from view"

    - **The Scenario**: This would involve creating a long hallway or large room that contains various pillars or large structures to which an enemy can move behind and temporarily be unseen. The enemy would be programmed to move between these structures, becoming seen and unseen for moments during the gameplay. The model could be positioned at one end of the area, watching the enemy from afar as it navigates the area. The job of the model would to be to shoot the enemy when it sees it, tracking it as it moves to and from cover (this could be by using a slow moving projective weapon such as a rocket launcher instead of the pistol which bullet's travel fast). 

    - **How to Measure Success**: The metric for this instance would be `interception rate`. This differs from the previous example which focuses on `shots_hit` and `shots_missed` as it shoots only when it sees an enemy. The goal here would instead be to capture and train it to proactively search for and follow an enemy, trying to hit it in anticipation (it sees the enemy go behind a structure, and shoots for where the enemy will end up as it leaves from its cover position). This would test its **internal model of object motion**.
    
    <div style = "text-align: center;">
        <img src="https://github.com/user-attachments/assets/b701633c-2572-42ac-bdf9-5474eecde0b3" alt = "Pillars Example" width = "500" height = "400">
    </div>

*Image taken from [DoomWorld](https://www.doomworld.com/) from this [post](https://www.doomworld.com/forum/topic/141807-doom-2-13-pillars/)*

<br><br>

- **Testing Spatial Awareness and Short-Term Memory**:

    The goal here would be to test the model's ability to build and maintain a mental map of its immediate surroundings (can tie in with the idea of SLAM/DSLAM), including the unseen parts.

    - **The Task**: "Find a key card (see below:) in a small maze"

    <img src = "https://github.com/user-attachments/assets/9bb5772c-00b4-4ceb-afe6-d96ba6cfe9f7" width = "500" height = "400" />
    
    *Image credit to [link](https://jalien.co.uk/product/doom-30th-anniversary-pixel-key-set/)*

    - **The Scenario**: This would require designing a small but relatively difficult maze, complete with dead-ends, and only one correct path. Once the key has been collected, the model must return to the beginning to open the door with the keycard and complete the level. The challenge here is that the level would feature intermittent lighting conditions, where the "lights" would turn on and off for a given period of time (e.g. a few a seconds), which would force the model to use its memory to navigate.
    
        As an extension, the model could be trained to remember the colour of door it has to open (from red, blue, and yellow) and then select the correct key at the end of the maze. To put-off collecting all the keys, negative rewards would be given for incorrectly selecting the wrong colour of keycard, and positive for the correct keycard. <br><br>

    - **How to Measure Success**: This would be **completion time**, as in how long it takes the model to get the keycard, return to the beginning, open the door, and complete the level. In the extension, we would be seeing if the additional keycards impose a longer completion time or not (i.e. it picks the wrong one, traverses back to the beginning and has to start over again etc...). Setting expected time-frames could help found the reward system; haven't finished after 5 minutes = negative reward, every minute from there on incurs more negative rewards ... positive reward for doing it in <5 minutes and a positive reward for completing the level. 

<br><br>

- **Testing Threat Assessment and Triage**: 

    The goal here would be to test the model's ability to prioritise targets based on the level of danger they impose.

    - **The Task**: "Survive against multiple types of enemy" <br><br>

    - **The Scenario**: The model is placed in a room where a few enemies spawn ($\ge2$ at least):

        >1. **Former Human**: Armed with a rifle, but the easiest enemy to kill in the game 
        >2. **Imps**: Hurls fireballs at the player and can move towards them. Slightly harder to kill but slow-moving
        >3. **Lost Soul**: Fast moving floating enemy that will launch itself at the player. Hard to kill
        >4. **Pinkies/Demons**: Large enemies that will run fast towards the player, have more health than the other enemies, and only uses close-range melee attacks.  <br><br>
        >
        >>The above number clasification also serves as a scale from `easiest -> hardest` to kill <br>

    - **How to Measure Success**: The major metric here would be **survival time** but we would also be analysing which enemies it targets first when seeing them, logging the model's decision making. Perhaps the reward system would measure how many types of enemy there are left. If the player shoots a lower-level threat before a higher level threat (i.e. there still exist high level enemies) then the model would get a negative reward ...

<br><br>

- **Testing Systematic Search and Exploration**:

    The goal here would be to test the model's ability to develop an efficient strategy at finding "secrets" (a term coined by doom for hidden switches and rooms etc...), instead of aimlessly walking around the level.

    **The Task**: "Find a small, hidden switch to open the exit and complete the level" 

    **The Scenario**: A large, open plan level would need to be created, filled with various objects and obstacles (i.e. visual clutter). Somewhere in this room would be a small switch hidden in an unsuspecting place (e.g. on the side of a pillar or in a poorly lit corner).

    **How to Measure Success**: The metric here would be `time_to_find_switch`. The agent's movements could be visualised to showcase it's path. We would want a model that uses a distinct search method, such as a grid search, instead of wandering around aimlessly, walking over already covered ground. 

---

<br><br>



<br>

## 2. Developing a Vision System (Referred to as the AI Agent/Model)

Simply, this part involves the creation of the AI model in which we want to play DOOM. The proposal here is to construct a Convolutional Neural Network (CNN) based model that can take as input a frame from the game, and as output an appropriate decision on how to proceed. In order to perfect the model as much as possible, this approach requires reinforcement learning to guide the model to the right decisions. 

### How the CNN would work:

1. **The Input**: The model receives a single frame of the game. This is an image, which is composed of pixels. This means that the data can be stored in an array such as numpy, or as a pytorch tensor (which is a very useful library for CNN development). 

2. **The Processing**: Here, the CNN acts as the model's visual cortex, processing the raw pixels to highlight important features such as the map's environment (walls, corridors, doors, etc...), enemy positions, and items. 

3. **The Decision Policy**: This part is based on the features that have been extracted by the CNN. It is another part of the network responsible for selecting which action is best (this is often referred to as a ***policy network***), and outputting the chosen command. 

4. **The Learning**: The model will learn through trial and error, in iterations ViZDoom refers to as ***episodes***. Reinforcement learning achieves this by providing the model with positive and negative rewards, with the goal of trying to get as many positive rewards as possible. These have been outlined in each example above, to give an idea of where these rewards are issued to the model. 

---

### CNN Definition

> A CNN is a type of deep learning model designed to process data that has a grid-like structure, such as images (which are 2D pixel grids)
> or time-series data (***in this case, the focus will be on IMAGES***). 
>     
> The major reason to use these comes from it's particularly powerful ability to automatically learn spatial hierarchies of features 
> (edges -> textures -> shapes -> objects) from raw input images. 
> 
> Key ideas behind a CNN:
> 
> 1. **Convolutional Layers**: These apply small filters (kernels) that slide across an image. Each filter then detects local patterns (for example this could be edges, corners, or colour gradients)
> 
> 2. **Pooling Layers**: These reduce spatial size (process called downsampling) to make the model more efficient and robust to small translations (an example of this is *max pooling* which keeps the most important activations)
> 
> 3. **Nonlinear Activation Functions**: An example of this is ReLU (Rectified Linear Unit) which introduces non-linearity, to allow CNNs to model complex relationships
> 
> 4. **Fully Connected Layers**: After feature extraction, these layers combine them to make predictions (most commonly a classification task)
> 
> ### Definitions
> 
> **What is an Activation Function?**: These are small mathematical operations which are applied to the output of a neuron (or a filter in CNNs) BEFORE it is passed onto the next layer. Essentially, this decides ***"Should this neuron activate strongly, weakly, or not at all?"***
> 
> **What is a Nonlinear Activation Function?**: Firstly, a linear function is much like a straight line: $f(x) = ax + b$. When you stack a linear function, the result is another linear function, this means that a network would be unable to model complex patterns. This is the benefit of a *nonlinear function* as it can bend, curve or threshold values, providing a network the ability to represent complex, nonlinear relationships (such as recognising edges, textures, or shapes in images). For this project, this would be a crucial aspect.
> 
> ## Common Nonlinear Activation Functions
> 
> 1. **ReLU (Rectified Linear Unit)**: This is defined as follows
> 
>     $f(x) = max(0, x)$
> 
>     Which does the following:
> 
>     - If the value is negative, OUTPUT 0
>     - If the value is positive, OUTPUT as is
> 
>     This is a simple and fast way to avoid linear stacking
> 
> 2. **Sigmoid**: This is defined as follows
> 
>     $f(x) = \frac{1}{1 + e^{-x}}$
> 
>     Which squashes values into the range (0,1). This is particularly useful when outputs need to be probabilities (as a probability lies in the space of 0% - 100% which is represented from the space of 0 - 1, using decimals). 
> 
> 3. **Tanh**: This is defined as follows
> 
>     $f(x) = \tanh(x)$
> 
>     Which squashes values into (-1,1). This is useful when values need to be centred. 
> 
> ## Example of How a CNN Can Be Used and Why Nonlinear Activation is Important
> 
> We want a CNN to process an image of a cat. If we do this linearly, the network could only draw straight-line decision boundaries, determining only bright vs dark pixels for example. This would be very unhelpful at determining if the picture is a cat or not. 
> 
> Instead, if we use a nonlinear activation function, the CNN could then go onto detecting curved edges (such as whiskers, eyes, arms) and then layer these features together to predict whether it sees a cat or not. 
> 
> ## Importance of Nonlinearity
> 
> A nonlinear activation function introduces flexibility into the network, letting it capture complex patterns in the data. Without them, a CNN would be no more powerful than a single-layer linear classifier. 


---

<br>

## 3. The Conclusion: How to Experiment

This project would be trying to prove the usefulness of AI agents for effective evaluation of visual systems. Specifically, this project is testing the usefulness of the ViZDoom environment in providing a suitable testing platform. 

To conduct the experiment, we would take the following approach:

>1. **Establish a Baseline**: Firstly, an AI model is trained and tested on one of the above examples. This model would serve as our baseline.
>
>2. **Introduce and Innovation**: The model's vision system would then be modified with a new technique (for example, this could be something along the lines of including a specific network layer that is theoretically better at motion processing). This then becomes model B.
>
>3. **Test and Compare**: Train model B in the same way as model A was trained, and compare the end results. This would immediately show any differences in performance between the two models, highlighting the effectiveness of the innovation. 
>
>4. **Conclusion**: The product of this experiment would provide an evaluation suite that demonstrates the innovation(s) provided allows for a measurable performance improvement (or perhaps it does not). This is the part that gives a quantifiable result which can then be documented in a report. 

