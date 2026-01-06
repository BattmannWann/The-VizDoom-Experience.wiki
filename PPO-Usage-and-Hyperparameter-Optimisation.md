"***PPO is a policy gradients method that makes policy updates using a surrogate loss function to avoid catastrophic drops in performance.***"
    
**What is a policy?** - "A policy is a set of actions an RL agent can take. In policy gradient methods, generally the agent starts with an initial policy, interacts with the environment, gets a reward, and the policy is improved using that reward Policy gradient algorithms typically have 2 steps. In the first step, transitions are gathered. In the second step, the policy is improved. Herein lies the issues: How much experience should the agent gather before updating the policy? How should it actually update the old policy to the new policy?"

"***PPO gathers trajectories as far out as the horizon (n_steps) limits, then performs a SGD update of minibatch size on all of the gathered trajectories for the specified number of epochs***" 
      
To break this down further:
      
- **Trajectory**: A sequence of interactions, denoted by: (s_0, a_0, r_0), (s_1, a_1, r_1), ..., (s_T, a_T, r_T), where 
            
            s_t = state (observation)
            a_t = actin chosen by policy 
            r_t = reward received
            
            - Thus, PPO DOES NOT update after every step and instead collects experience and learns from it in batches. 
            
- **n_steps**: AKA the 'rollout horizon' which specifies the maximum number of environment steps PPO collects per environment before stopping
                   and updating the policy. E.g. if `n_steps` = 2048 and `n_envs` = 1, then this amounts to (2048 * 1) transitions,
                                                 if `n_steps` = 2048 and `n_envs` = 8, then this amounts to (2048 * 8 = 16384) transitions
                   An IMPORTANT consideration for determining this must consider that episodes CAN end early (due to death, timeout, etc...) but, PPO will continue to collect until it reaches n_steps, thus, possibly spanning multiple episodes. 
    
                
- **SGD Update**: This corresponds to the actual 'learning' phase, as PPO switches to 'learning mode' and updates its value networks using an algorithm. 
                      This example uses SGD but more explicitly, PPO uses Adam (a variant) for this task. 
                      
        
- **Minibatches**: The horizon/rollout buffer may contain several thousands of transitions, however, PPO does not update the network using all of them and instead:
        
    - The buffer is shuffled and split into minibatches of specified size (`batch_size`)
    - Specifically, we can calculate it exactly (using an example here): 
            
                n_steps = 2048
                batch_size = 256
                
                Thus, the number of minibatches per epoch = (2048 / 256) = 8
                
                
- "Performs the update on all gathered trajectories": What this actually means is that PPO reuses the same collected data multiple times, such that every transition in the rollout buffer is used for learning multiple times before new data is collected. This is what it means when PPO is referred to as being 'sample-efficient', but more importantly why it must be proximal (the updates are 'clipped').
                                                              

- "For a specified number of epochs": What exactly is an epoch? A single epoch means one full pass over the entire rollout buffer. A value can also be calculated to help demonstrate this:
    If:
                                              
    - Rollout size (n_steps) = 2048
    - batch_size = 256
    - n_epochs = 10
                                                
    Then PPO performs (2048 / 256 = ) 8 minibatches * 10 epochs = 80 gradient updates, while using ALL of the same rollout data. 
    Once the epochs complete: The rollout buffer is discarded; PPO collects new trajectories; the process repeats all over again
                                                                                       

**Thus, to summarise all the aforementioned points**: PPO first plays the game (in this case) for a fixed number of steps (n_steps) and stores everything it experiences. Once enough experience is collected, it stops playing and repeatedly trains the policy network on this same data, using small random chunks (minibatches) for several full passes (epochs) before discarding the data and starting again. 
        

**What intuition can then be gained from these parameters?**
    
    - Large `n_steps` 
            -> More stable advantage estimates
            -> Slower reaction to new behaviour
            
    - More epochs
            -> Better use of data
            -> Higher risk of overfitting / policy collapse
            
    - Smaller minibatches
            -> Noisier gradients
            -> Better exploration
            
These help explain why PPO can appear 'stubborn' early on, stick with bad behaviours for too long, and has the ability to suddenly improve after an update. 
    
    
Next, we must address Clipping, Gamma, Lambda, and KL Target; more explicitly, how to actually update the new policy from the old policy. We must take caution here as "if the policy is updated in too large a step, policy performance can collapse drastically and never recover. PPO uses a surrogate loss function to keep the step from the old policy to the new policy within a safe range." - More can be seen about this reading the PPO paper but it is not pertinent to include here. 

**How do we actually tackle this?** Lets first consider the following:

- When PPO updates the policy, it is modifying the parameters $\theta$ of a neural network: $$\pi_{\theta}(a | s)$$. <br>If the update is too aggressive then the policy may suddenly prefer very different actions, previously good behaviour can vanish, and performance can collapse and not recover. This problem is particularly severe in policy gradient methods as:

    - The learning signal is noisy
    - Small estimation errors can be amplified by large updates

    Hence, ***we must control how far the new policy moves away from the old policy***. This moves us on to **Clipping**: The Core PPO Mechanism.

- To compare the old and new policies, PPO uses the following: <br> 

    ## $r_{t}(\theta) = \frac{\pi_{\theta}(a_{t} | s_{t})}{\pi_{\theta_{old}}(a_{t} | s_{t})}$

    where:
    - $r_{t} = 1$ -> No change
    - $r_{t} > 1$ -> Action is now more likely
    - $r_{t} < 1$ -> Action is now less likely

    **What does clipping actually do?**:

    - If the policy change is small, learning proceeds normally
    - If the policy change is too large, the objective is flattened
    - This prevents excessive updates in a single direction

    In simple terms, PPO refuses to reward updates that change the policy too much, even if the gradient says it may improve performance. 


A further important characteristic to discuss is **Reward Discounting**. This is handled by the gamma term ($\gamma$), which specifically determines how much future rewards matter in respect to immediate rewards. We can interpret gamma like so:

- $\gamma \approx 0.99 \rightarrow$ long-term planning
- $\gamma \approx 0.9 \rightarrow$ short-term optimisation

Gamma is important as it directly shapes the value function, where the value function shapes the advantage, and the advantage shapes the policy gradient. In other words, ***gamma indirectly controls how far the policy wants to move***.

Next is **Lambda ($\lambda$)** which is used in the Generalised Advantage Estimate (GAE). Without going into too much detail, lambda essentially is responsible for the following:

- **High Lambda ($\approx 0.95-1.0$)**: Results in lower bias, higher variance, and more sensitive updates.
- **Low Lambda ($\approx 0.8$)**: Results in higher bias, lower variance, and more conservative updates

Thus, ***Lambda affects how confident PPO is when adjusting the policy***.  

<br>

**KL Target - The Failsafe Measure**. Simply, this measures how different the new policy is from the old one. PPO tracks the observed KL divergence during training and if KL exceeds a threshold then:

- The learning rate may be reduced
- Training for that rollout may stop early

However, this is solely a failsafe measure since this is primarily handled by clipping.

<br>

**The Full PPO Objective**: PPO does NOT optimise a single loss but instead optimises the following function:

## $\mathbb{L} = \mathbb{L}^{policy} - c_{1}\mathbb{L}^{value} + c_{2}\mathbb{L}^{entropy}$
    
where:
    
- c1: The value function coefficient; controls how much PPO cares about accurate value prediction. If it is:
    - **Too Low**: it results in bad advantages and noisy policy updates
    - **Too High**: policy learning slows and value dominates training 

- c2: The entropy coefficient; encourages randomness when high or determinism when low. PPO includes this to:
    - Prevent premature convergence
    - Encourage exploration
    - Ensure early training gets the most out of its experiences
    - **Too Small** $\rightarrow$ Policy collapses early and the agent stops exploring
    - **Too High** $\rightarrow$ Policy never settles and the performance plateaus

<br>

### Overall Summary of PPO Methods

> PPO updates the policy cautiously by comparing it to the previous policy, clipping excessive changes, shaping the learning signal with discounted and smoothed advantages, monitoring policy divergence, and balancing exploitation, value accuracy, and exploration through multiple loss terms. 

---
*Quotes taken [from:](https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe)*