---

## Proximal Policy Optimisation
 
Main Goals:

- **Make it easy to implement**

- **Have efficient sampling**

- **Make it easy to tune**

<br>

Facts:

(The below is taken from an [Arxiv Insights Youtube Video](https://www.youtube.com/watch?v=5P7I-xPq8u8))

- **Main difference compared to other algorithms/implementations is use of a Policy Gradient Method**: Unlike popular Q-Learning approaches such as DQN, that can learn from stored, offline data, **PPO learns online**
    
    On-Policy vs Off-Policy

    - **On-Policy**: Agent CAN pick actions and always follows its OWN policy

    - **Off-Policy**: Agent CANNOT pick actions. It learns with exploration, from its expert (which is imperfect), and from sessions (i.e. recorded data)

<br>

- **What does it mean to 'Learn Online'?**: It means that it doesn't use a replay buffer to store past experiences but, instead learns DIRECTLY from what the agent encounters (i.e. from percepts) in the environment. Once a batch of experience has been used to do a gradient update (i.e. back propagation), the experience is then DISCARDED and the policy moves on.

    Deep-Q Approach:

    <img width="781" height="413" alt="Deep_Q_Network_Algorithm" src="https://github.com/user-attachments/assets/2ef50079-9afe-44bc-a833-54473ab0928b" />


    PPO Approach:

    <img width="846" height="253" alt="PPO_Learning_Online" src="https://github.com/user-attachments/assets/4255bc0a-eba8-48da-ba87-015b4213c4c5" />

    <br>

    A consequence of this is that Policy Gradient Methods are ***less sample efficient*** than Q-Learning methods since they only use the collected experience once for doing an update.

    Policy Gradient Methods usually start be defining the policy gradient laws as the ***expectation over the log of the policy actions times an estimate of the advantage function***:

    <img width="360" height="66" alt="Policy_Gradient_Formal_Definition" src="https://github.com/user-attachments/assets/0f20b882-9e9b-42a5-ab32-dd2f41eb688a" />

    What does any of this mean?

    - # **First Term of $\pi_{\theta}$**: The policy, a neural network that takes the observed states from the environment as an input, and suggests actions to take as an output

    - # **Second Term of $\hat{A_{t}}$**: Advantage function which tries to estimate what the relative value is of the selected action in the current state

    - # *Combined* $log \pi_{\theta} (a_{t} | s_{t})$: The log probabilities from the output of the policy network

    <br>

    How do we compute the Advantage Function? We need the ***discounted sum of rewards*** and a ***baseline estimate***

    - **Discounted Sum of Rewards**: Can be referred to as the return. This is essentially a weighted sum of all the rewards the agent received during each time step in the current episode. The discount factor $\gamma$ which can be seen in the equations below, is usually somewhere between [0.9, 0.99]. This accounts for the fact the agent cares more about rewards that it can get quickly versus the same reward it could get 100 time steps from now. This idea has been taken from interest in the financial setting - i.e. getting money tomorrow is usually more valuable then getting the same amount of money a year from now. 

        <img width="539" height="347" alt="Discounted_Sum_Rewards" src="https://github.com/user-attachments/assets/9e4fdcd8-0303-42f7-b864-414e0243f447" />
        <img width="837" height="612" alt="Return_Definition" src="https://github.com/user-attachments/assets/b6ea1ac1-0f02-4b67-8f8a-6ff0a6eed628" />

    <br>

    - **Advantage**: This is calculated after the episode sequence was collected from the environment. In other words, ***we know all the rewards***, this means there is no guessing involved in computing the discount or return because we already know what happened. This can be seen in the paper's pseudocode:

        <img width="1166" height="485" alt="Advantage_Calculation_Point" src="https://github.com/user-attachments/assets/3c0cc6af-889f-46a5-a517-d232862ae9ae" />

    <br>

    - **Baseline/Value Function**: Second part of the Advantage Function. This attempts to provide an estimate of the discounted sum of rewards from this point onwards. In other words, it is trying to guess what the final return is going be in this episode, starting from the current state (*see figure A*). During training, this neural net that is representing the value function is going to be frequently updated using the experience that the agent collects in the environment as this is a *supervised learning problem* (*see figure B*). You are taking states as an input and the neural net is attempting to predict what the discounted sum of rewards is going to be from this state onwards.

        Notice that since this value estimate is the output of a neural net, this is going to be a ***noisy estimate***; i.e. there is going to be some variance since the network isn't always going to predict the exact value of that state, resulting in a noisy estimate of the value function.

        Figure A: <br> <img width="532" height="659" alt="Value_Function" src="https://github.com/user-attachments/assets/b9d04dea-e06f-41df-b3db-e81aac982448" />

        Figure B: <br> <img width="748" height="443" alt="Value_Function_Update_Context" src="https://github.com/user-attachments/assets/6d2eb5b3-54bc-4e14-bfef-c324ec481807" />


    <br>

    - **Conclusion to Calculation**: The advantage function is then a result from subtracting the discounted rewards by the baseline estimate:

        ## $\hat{A} = Discounted \space Rewards - Baseline \space Estimate$

        What the advantage function is actually doing is answering the question: 
        "how much better was the action taken, based on the expectation of what would normally happen in that state?". 
        In other words, was the action that the agent took better than expected, or was it worse?

        So, by then multiplying this with the log probabilities of the policy actions, this provides the ***final optimisation objective*** that is used in policy gradients.

            What is the objective function doing?

            Essentially, if the advantage estimate was positive (i.e. the actions taken by the agent in the sample trajectory resulted in better than average return), the probability is increased in selecting these actions again in the future, when the same state is encountered.

            On the other hand, if the advantage function was negative, then the likelihood of selecting these actions will be reduced

    <br>

    **What is the issue with using basic gradient descent?**: If we keep running gradient descent on one batch of collected experience, what happens is that the parameters will be updated in the network, in a way that is far outside of the range where for the data was collected, for example, the advantage function which is already a noisy estimate of the real advantage function is going to be completely wrong. This, in a sense, destroys the policy when constantly running gradient descent on a single batch of collected experience.

    A successful approach in solving this issue was proposed by ***trust-region methods***: Make sure that when updating the policy you don't move too far away from the old policy. Such idea was adopted in a paper called **Trust Region Policy Optimisation (TRPO)**, which is the whole basis on which PPO has been built.

    <br>

    **How do we ensure that the updated policy doesn't move too far away from the current policy?**: This was solved by TRPO's KL constraint to the optimisation objective. The KL constraint ensures that the new updated policy doesn't move too far away from the old policy. The problem with this constraint is that it adds a lot of additional overhead to the optimisation process, which sometimes leads to undesirable training behaviour.

    **How then does PPO Solve this further issue?**: PPO adds this constraint directly into the optimisation objective

<br><br>

---

### PPO Optimisation Objective

First, lets define some important concepts:

- **$r_{t} (\theta)$**: The probability ratio between the new updated policy outputs and the outputs of the previous old version of the policy network. So, given a sequence of samples actions and states, this value will be larger than 1 if the action is more likely now than it was before. It will be somewhere between 0 and 1 if the action is less likely now than it was before the last gradient step. In the context of the paper, this is found here:
    
    <img width="1173" height="548" alt="R_Theta" src="https://github.com/user-attachments/assets/37bec725-72d3-4e7b-99e6-2d8bd091e646" />

    <br>

- Multiplying $r_{t} (\theta)$ with the advantage function provides the **normal TRPO objective** in a more readable form:

    <img width="727" height="145" alt="TRPO_Objective" src="https://github.com/user-attachments/assets/88bac385-a255-4a20-a8f1-2520a72a4ea3" />

    <br><br>

Using these notations provides us with the ability to represent the central objective function used in PPO:

<img width="645" height="87" alt="PPO_Objective" src="https://github.com/user-attachments/assets/d2112cff-b217-427f-b127-a2861600fad9" />

- The objective function that PPO optimises is an expectation operator - $\hat{E_{t}}$. This means it will be computed over batches of trajectories, where the operator is taken over the minimum of two terms:

    1. $r_{t} (\theta) \cdot \hat{A_{t}}$: Probability ratio multiplied with the advantage function -> **The default objective for normal policy gradients, pushing the policy towards actions that yield a high positive advantage over the baseline**.

    2. $clip(r_{t}(\theta), 1 - \epsilon, 1 + \epsilon) \cdot \hat{A_{t}}$: Similar to the 1st with the difference being that is contains a truncated version of the ratio by applying a clipping operation using epsilon values subtracted and added by 1. Epsilon is usually around 0.2 

The final result is calculated by taking the minimum over these two terms. 

<br>

**Why use Clipping?**: This derives from the fact that the advantage function can be positive or negative. In the case of a positive advantage function, that has become more probable after the last gradient step, we don't want to keep updating too much as this stifles the benefits (seen when r gets too large and the benefits plateau). So, the function gets clipped to limit the effect of the gradient update. The same goes for the negative direction as if the action was bad, and it has thus become less probable, we don't want to keep reducing the likelihood too much for now. This relates to the purposeful fact that the advantage function is noisy such that we don;t destroy a policy based on a single estimate. 
    

**PPO commonly outperforms the TRPO variant, showcasing the usefulness of the simpler objective function**.


---

### Entire PPO Algorithm

There are two alternating threads in PPO: 

1. In the first thread, the current policy is interacting with the environment, generating episode sequences for which the advantage function is immediately calculated for, using the fitted baseline estimate for the state values

2. After various iterations of episodes, the second thread collects all of the experience and runs gradient descent on the policy network using the clipped PPO objective

<br>

The final loss function that is used to train an agent is the ***sum of the clipped PPO objective plus two additional terms:***

<img width="1203" height="277" alt="Final_Training_Objective_In_PPO" src="https://github.com/user-attachments/assets/2a828ae4-224a-48b5-8e4e-3baea98af578" />


- **First Term**: This is responsible for updating the baseline network. More specifically, it is the part of the network graph that is in charge of estimating how good it is to be in that particular state (i.e. what is the average amount of discounted rewards that is expected to be received from this point onwards)

- **Second Term**: Referred to as the Entropy Term. This is responsible for ensuring that the agent does adequate exploration during training. 

    How does it do this? The entropy of a stochastic variable, which is driven by an underlying probability distribution, is the average amount of bits that is needed to represent its outcome. It is a measure of how unpredictable an outcome of this variable really is. Thus, maximising its entropy forces a wide spread over all possible options, resulting in the most unpredictable outcome. This helps push the policy to behave a little more randomly to help drive exploration during training, until the other parts of the objective dominate over it.

- **Hyperparameters**: These are $c_{1}$ and $c_{2}$. These weigh the contributions of the two parts in the loss function

<br>

In contrast to discrete action policies that output the action choice probabilities, the PPO policy head outputs the parameters of a Gaussian distribution for each available action type. When running the agent in training mode, the policy will sample from these distributions to get a continuous output value for each action head. 

---

<br><br>

### PPO Summary:

> **PPO is a state of the art policy gradient method, where the algorithm has the stability and reliability of TRPO while being significantly simpler to implement, requiring only a few tweaks to vanilla policy gradient methods. Additionally, it can be used for a variety of RL tasks**

---

## Examples:

- [RL Adventure 2 PPO](https://github.com/higgsfield-ai/higgsfield/blob/main/higgsfield/rl/rl_adventure_2/3.ppo.ipynb)

- [Stable Baselines 3 GitHub Repository](https://github.com/DLR-RM/stable-baselines3?tab=readme-ov-file#example)