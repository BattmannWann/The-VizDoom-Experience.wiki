# Notes on The ViZDoom Experience Project

<img width="400" height="100" alt="image" src="https://github.com/user-attachments/assets/698ac60f-afa5-4d41-94eb-265f32ae5551" align-text = "center" /> <br>
*Image credit to [ViZDOOM](https://vizdoom.cs.put.edu.pl/)* <br><br>

This revised collection of notes serves as the definitive aims and directions of the project after the initial research and planning phase. The [Original Notes](https://github.com/BattmannWann/The-VizDoom-Experience/wiki/Initial-Project-Notes/_edit) still serve as a useful basis to understand where the ideas and basic implementation details came from.

---

## Project Description

This project was proposed and supervised by [Dr. Gerardo Aragon Camarasa](https://www.gla.ac.uk/schools/computing/staff/gerardoaragoncamarasa/#/)

A key difficulty in developing CNN based computer vision systems is managing how to test and train visual systems. When a new visual processing strategy is being developed, testing this effectively is extremely challenging: often standard image tests, such as classifying image datasets, fail to test key innovations effectively.

In psychology research, any new visual processing strategy that affords an additional visual processing performance improvement, say 3%, is considered to be a worthwhile mechanism to study. Accordingly, designing effective test strategies which can evaluate subtle visual processing improvements has become a significant challenge in evaluating visual processing innovations effectively.

This project proposes to tackle the issue of effective evaluation of visual processing algorithms and systems within the ViZDoom environment. [ViZDoom](http://vizdoom.cs.put.edu.pl/) has been designed to allow vision researchers to construct visual spaces/tasks and navigate these, within the context of the classic computer game Doom.

This project aims to develop a vision system evaluation suite within a ViZDoom environment supporting a range of game playing scenarios relevant to evaluating the significance active vision plays on model performance. Therefore, it will be necessary to both develop the ViZDoom test scenario and also a vision system capable of undertaking a range of visual processing tasks required to evaluate the implemented ViZDoom scenario. 

---

## Breakdown of the Project Description and Background

This project will utilise a Convolutional Neural Network (CNN) trained using a Proximal Policy Optimisation (PPO) algorithm to learn and extract spatial features related to completing the assigned task through the provided scenario(s). This process will leverage reinforcement learning techniques through reward parsing and investigate the effects of active vision on model performance. 

### Background

So, ***what is active vision?***. Active vision is the process of a model having explicit and emphasised control over a visual sensor (e.g. a camera) which provides them the ability to perceive its environment from different viewpoints. The active part reflects back to what is meant by an emphasised control, forcing and/or providing incentives for the model to (more effectively) use its camera during training. Active vision began with understanding how humans interact and perceive their environment, with studies on the human aspect a fairly mature research problem, serving as the basis for the development of active visual systems in robotics and AI.  

Standard approaches in the past instead used more static and limited viewpoints of the provided scenario, which provided difficulties during training. The overall goal is to understand if providing an agent the ability to change its point of view(s) allows it to better interact with its environment, form stronger connections through its weights and biases, and improve overall model performance in comparison to a baseline model with no active visual component. 

### Project Adaptation

The project will thus attempt to achieve the following:

> 1. **Design and Implement Test Scenarios and Environments**
> 2. **Develop the Baseline and Active Vision Models**
> 3. **Train the Models**
> 4. **Evaluate Model Performance**

---

## 1. Develop the ViZDoom Test Scenarios and Environments

Scenarios are that which define the task assigned to a model, highlighting objectives, model actions, and desired outcomes. Environments are the concrete implementation(s) of the scenario, created through Doom map `.wad` files. The concrete implementations for this project are the following:

**Scenario**:

- **Cacodemon Recognition**: An enemy (or thing as referred to by Doom syntax - see the [Enemies/Things Wiki Page](https://github.com/BattmannWann/The-VizDoom-Experience/wiki/Enemy-and-Thing-Types) for more details) called a 'Cacodemon' is required to be located and killed by the AI agent. 

<div style = "text-align: center;">
  <img width="183" height="213" alt="Cacodemon" src="https://github.com/user-attachments/assets/71dbbe06-d095-4240-8b46-21e11f15c571" />
</div>

*Image credit to the [Official Fandom DOOM Wiki](https://doom.fandom.com/wiki/Cacodemon/Doom) added by user [XZippy](https://doom.fandom.com/wiki/User:XZippy)*

<br>

**Environments**: Under the given scenario are three implementations, referred to as levels to highlight that each environment is provides a more difficult challenge for the agent to complete its given task:

- **Level 1**: A simple map that contains very uniform textures and a single Cacodemon. 

- **Level 2**: A more developed map that contains torches to provide visual cluttering and two extra enemy types for occlusion; the 'Pain Elemental' and the 'Lost Soul'

- **Level 3**: A significantly more developed map, that is slightly bigger, contains different wall textures, a few more torches, and two additional enemy types on top of the Pain Elemental and Lost Soul; the 'Cyberdemon' and the 'Zombieman'.

These levels are thus created using `.wad` files, which each contain custom ACS scripting to manage and implement the reward system for shaping model learning. For further configuration of the Doom maps, `.cfg` files have been created to further fine-tune the environment setups. 

Each of the files created are the following:

- **.wad and .cfg Files**: Follow the naming convention of `Cacodemon_Recognition_`

    - `...most_basic.wad/.cfg`: Level 1
    - `...basic.wad/.cfg`: level 2
    - `Final.wad/.cfg`: Level 3
    

<br><br>

## 2. Baseline and Active Vision Model Development

As the project will be developed using the Stable Baselines 3 framework, which is a wrapper of the Gymnasium environment, a separate, custom Gymnasium environment needs to be created for each model type, defining everything concerning how the agent can interact with and perceive each environment. To train models, separate files need to be created that then pull in the custom environments and run them using Stable Baselines 3.  

- **Gymnasium Environments**: 

    - `Baseline_Cacodemon_recognition_env.py`
    - `Active_Visual_Cacodemon_Recognition_env.py`

<br><br>

## 3. Model Training

Models will be trained for both types over all levels. Training will be from scratch on each level, NOT following a curriculum learning approach to truly test the difference between each level and between each model on each level. The training files used are the following:

- **Training Files**: Follow the naming convention of either `Baseline_training_lvl_` or `Active_visual_model_training_lvl_`

    - `...1.py`: Corresponds to Level 1
    - `...2.py`: Level 2
    - `...3.py`: Level 3

<br><br>

## 4. Model Evaluation

After both the model types have been trained on all levels, performance between each level and each type will be carried out, analysing overall rewards per each evaluation iteration of 20 episodes, how long training took for each model type per level and per model, and a conclusion made on whether or not an active vision approach provides significant benefits to model performance. 

---



---

## References

- 

