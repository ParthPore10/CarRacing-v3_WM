
# World Models from Scratch on CarRacing-v3

## Overview

This project is a hands-on implementation of the core ideas behind **World Models** using the `CarRacing-v3` environment from Gymnasium.

The goal was not to reproduce the original paper at full scale, but to understand the complete pipeline by building each component from scratch:

- **V** — a Variational Autoencoder (VAE) that compresses raw RGB observations into a compact latent representation.
- **M** — a recurrent dynamics model that learns how the latent state changes as actions are taken.
- **C** — a small controller that receives the current latent state and recurrent memory and outputs steering, throttle, and brake commands.

The final pipeline is:

![World Models pipeline](Assests/img1.png)

The project also explores an **MDN-RNN** version of the memory model and compares it against a deterministic LSTM baseline.

---

# 1. Why Build a World Model?

A reinforcement-learning agent acting directly from images has to solve several problems at the same time:

1. Understand the visual scene.
2. Remember recent motion.
3. Learn the dynamics of the environment.
4. Decide which action to take.
5. Optimize long-term reward.

World Models separate these responsibilities.

Instead of asking one giant neural network to learn everything, the problem is decomposed into:

```text
V: "What do I see?"
M: "What happens next?"
C: "What should I do?"
```

This makes the architecture much easier to reason about.

---

# 2. Environment

The project uses:

```text
Gymnasium CarRacing-v3
```

Each observation is an RGB image:

```text
96 × 96 × 3
```

That means every raw state contains:

```text
96 × 96 × 3 = 27,648 pixel values
```

The continuous action is:

```python
[steering, throttle, brake]
```

with ranges approximately:

```text
steering : [-1, 1]
throttle : [ 0, 1]
brake    : [ 0, 1]
```

A typical action might look like:

```text
[0.46, 0.60, 0.14]
```

which corresponds to:

```text
steer right
moderate throttle
small amount of braking
```

---

# 3. Stage V — Variational Autoencoder

## 3.1 Why Compress the Image?

Predicting the next raw `96×96×3` frame directly is expensive.

Instead, the image is encoded into a much smaller vector:

```text
27,648 pixel values
        |
        v
     VAE Encoder
        |
        v
32-dimensional latent vector
```

The latent representation is denoted:

```text
z_t
```

The 32 latent dimensions are learned automatically.

They do not have manually assigned meanings such as:

```text
z[0] = road direction
z[1] = velocity
z[2] = grass
```

Instead, the encoder discovers its own representation of useful visual structure.

---

## 3.2 VAE Architecture

The encoder uses convolutional layers:

```text
Input: 3 × 96 × 96

3   -> 32
32  -> 64
64  -> 128
128 -> 256
```

with spatial dimensions:

```text
96 -> 48 -> 24 -> 12 -> 6
```

The final feature map has shape:

```text
256 × 6 × 6
```

which gives:

```text
256 × 6 × 6 = 9216
```

features after flattening.

Two fully connected heads are then used:

```text
9216 -> mu      (32)
9216 -> logvar  (32)
```

The decoder performs the reverse transformation using transposed convolutions.

---

# 4. Reparameterization Trick

A VAE does not directly output one fixed latent vector.

It outputs parameters of a distribution:

```text
mu
log variance
```

The latent is sampled using:

```python
std = torch.exp(0.5 * logvar)
epsilon = torch.randn_like(std)
z = mu + epsilon * std
```

Mathematically:

```text
z = μ + σ ε
```

where:

```text
ε ~ N(0, 1)
```

This is called the **reparameterization trick**.

The randomness is moved into `epsilon`, while `mu` and `sigma` remain differentiable.

For example:

```text
mu = 5.0
sigma = 1.0
epsilon = 0.5

z = 5.0 + 1.0 × 0.5
z = 5.5
```

If `mu` changes slightly to `5.01`, then:

```text
z = 5.51
```

so gradients can flow smoothly through the sampling operation.

---

# 5. VAE Loss

The VAE was trained using:

```text
Total Loss = Reconstruction Loss + beta × KL Loss
```

The implementation used:

```python
def vae_loss(reconstruction, original, mu, logvar, beta=1e-4):
    reconstruction_loss = F.mse_loss(
        reconstruction,
        original,
        reduction="mean"
    )

    kl_loss = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss
```

The reconstruction loss forces the VAE to preserve image content.

The KL term encourages the latent space to stay close to a normal distribution.

---

# 6. VAE Problems Encountered

## 6.1 Flattened Dimension Mismatch

An early error was:

```text
mat1 and mat2 shapes cannot be multiplied
12544 vs 9216
```

The expected flattened feature size was:

```text
256 × 6 × 6 = 9216
```

but one convolution accidentally used a different kernel size and produced:

```text
256 × 7 × 7 = 12544
```

The fix was to make the convolution parameters consistent:

```text
kernel_size = 4
stride = 2
padding = 1
```

for each downsampling block.

---

## 6.2 Reconstruction Batch Mismatch

Another error occurred when a reconstruction batch of size `64` was compared with a sample batch of size `8`.

The fix was simply to compute reconstruction loss against the current training batch rather than an unrelated sample batch.

---

## 6.3 Tiny Negative KL Loss

A KL value around:

```text
-9.85e-05
```

was observed.

Theoretical KL divergence is non-negative, but tiny negative values can occur from floating-point numerical error when the true value is extremely close to zero.

This was not treated as a model failure.

---

# 7. Creating the Latent Dynamics Dataset

After training the VAE, raw observations were encoded into latent vectors.

For dynamics training, the deterministic encoder mean was used:

```python
mu, logvar = vae.encode(batch)
```

rather than sampling `z`.

This makes the same image map to the same latent vector.

The original dataset contained:

```text
z_current : [N, 32]
actions   : [N, 3]
z_next    : [N, 32]
```

---

# 8. Why Use the Encoder Mean Instead of Sampled z?

If sampled latent states were used:

```text
same image -> slightly different latent every time
```

then the memory model would have to learn both:

```text
environment dynamics
+
VAE sampling noise
```

Using `mu` removes this unnecessary source of randomness.

---

# 9. Stage M — Memory / Dynamics Model

The dynamics model attempts to learn:

```text
current latent + action -> future latent
```

Initially:

```text
(z_t, a_t) -> z_(t+1)
```

The input dimension is:

```text
32 latent values
+
3 action values
=
35 values
```

An LSTM is used to maintain temporal memory.

---

# 10. Why an LSTM?

A single image may not contain enough information about motion.

For example, two visually similar states could correspond to:

```text
car moving quickly
car nearly stopped
car rotating left
car rotating right
```

The LSTM hidden state stores recent temporal information:

```text
h_t
```

So the recurrent model behaves approximately like:

```text
(z_t, a_t, h_t)
        |
        v
(z_(t+1), h_(t+1))
```

The hidden size used was:

```text
128
```

---

# 11. Deterministic MemoryModel

The initial recurrent model was:

```python
class MemoryModel(nn.Module):
    def __init__(
        self,
        latent_dim=32,
        action_dim=3,
        hidden_dim=128
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.predict_next = nn.Linear(
            hidden_dim,
            latent_dim
        )

    def forward(self, z, actions, hidden=None):
        x = torch.cat([z, actions], dim=-1)

        lstm_output, hidden = self.lstm(
            x,
            hidden
        )

        predicted_next_z = self.predict_next(
            lstm_output
        )

        return predicted_next_z, hidden
```

The model was trained with:

```text
Mean Squared Error
```

between predicted and actual future latents.

---

# 12. MemoryModel Problems Encountered

Several implementation bugs were encountered.

## Wrong action dimension

At one point:

```text
action_dim = 32
```

was accidentally used.

The correct CarRacing action dimension is:

```text
3
```

Without this fix, the LSTM expected the wrong input size.

---

## Stale variable name

The forward method used a stale variable named `action` rather than the intended `actions`.

This was corrected to:

```python
torch.cat([z, actions], dim=-1)
```

---

## LSTM hidden-state argument

An error occurred from calling:

```python
self.lstm(x, hidden=hidden)
```

The fix was:

```python
self.lstm(x, hidden)
```

---

# 13. First Major Experimental Problem — Adjacent Frames Were Too Similar

The original data predicted:

```text
z_t -> z_(t+1)
```

The measured actual latent change was:

```text
0.000588
```

which is extremely small.

This means adjacent CarRacing frames were almost identical.

---

# 14. Persistence Baseline

A simple baseline was introduced:

```text
predict next latent = current latent
```

or:

```text
z_hat_(t+1) = z_t
```

This is called a **persistence baseline**.

On the original data:

```text
Persistence MSE ≈ 4.84e-07
MDN rollout MSE ≈ 0.015
```

The persistence baseline dramatically outperformed the learned model.

This revealed that the problem was not primarily architecture quality.

The training target itself was almost trivial.

---

# 15. Why the Persistence Baseline Matters

A model having a small MSE is not enough.

It must outperform a trivial strategy.

For nearly static data:

```text
"nothing changes"
```

can be an extremely strong prediction.

This baseline became one of the most important diagnostic tools in the project.

---

# 16. Frame Skip Solution

To create more meaningful dynamics, the data collection process was changed.

Instead of:

```text
t -> t+1
```

the same action was held for four simulator steps:

```text
t -> t+4
```

using:

```python
FRAME_SKIP = 4
```

Conceptually:

```text
state at t
   |
apply same action
   |
step 1
step 2
step 3
step 4
   |
   v
state at t+4
```

This gave the car enough time to visibly respond to the action.

---

# 17. Data Collection Bug

A naming issue occurred because `observations` had previously been converted to a NumPy array.

Calling:

```python
observations.append(...)
```

then failed because NumPy arrays do not have Python list `.append()` behavior.

The fix was to initialize:

```python
observations = []
actions = []
next_observations = []
```

and convert them into arrays only after collection.

Another typo used:

```python
dtype=np.uint32
```

for images.

This was corrected to:

```python
dtype=np.uint8
```

---

# 18. Frame Skip Tensor Bug

After collecting frame-skip data, the first persistence test unexpectedly produced:

```text
Frame-skip-4 persistence MSE: 0.0
latent change: 0.0
```

This was clearly suspicious.

The raw images were checked:

```text
Same arrays: False
Mean pixel change: 1.5385613
Sample 0 pixel change: 45.537724
```

So the data collection was correct.

However, the tensors were accidentally created from the same source array.

After fixing the tensor creation:

```text
Tensor difference: 0.006033589
Exactly equal: False
```

This matched the expected normalization:

```text
1.538 / 255 ≈ 0.00603
```

---

# 19. Frame Skip Result

After correcting the encoding pipeline:

```text
Frame-skip-4 persistence MSE: 0.00154109
Frame-skip-4 latent change: 0.00473915
```

This was a major improvement.

The future latent was now meaningfully different from the current latent.

The dynamics model finally had a non-trivial learning problem.

---

# 20. Retraining the Deterministic Memory Model

The new model learned:

```text
(z_t, a_t) -> z_(t+4)
```

The result was:

```text
Memory Model MSE: 0.0001326
Persistence MSE:  0.0014794
```

The memory model was roughly:

```text
11× better
```

than simply copying the current state.

This was the first strong indication that meaningful action-conditioned dynamics had been learned.

---

# 21. Recursive Rollout

A one-step prediction is not enough for a world model.

A world model must eventually use its own predictions:

```text
real z_t
   |
   v
predicted z_(t+4)
   |
   v
predicted z_(t+8)
   |
   v
predicted z_(t+12)
```

This is called a **recursive rollout** or imagined rollout.

---

# 22. Rollout Drift

On an early sequence:

```text
Recursive rollout MSE: 0.00144
Persistence MSE:       0.0000126
```

The model looked poor.

However, the selected trajectory itself was almost static.

For static trajectories, persistence is naturally difficult to beat.

---

# 23. High-Motion Sequence Testing

The transition with the largest latent change was found:

```text
index: 2250
latent change: 0.7399866
action: [0.4603, 0.6014, 0.1365]
```

Continuity was verified:

```text
Sequence continuity error: 0.0
```

meaning:

```text
z_next[i] == z_current[i+1]
```

for the tested segment.

---

# 24. High-Motion Rollout Results

On this genuinely dynamic trajectory:

```text
Step 1  | Model: 0.125943 | Persistence: 0.761379
Step 2  | Model: 0.019852 | Persistence: 0.961638
Step 3  | Model: 0.003055 | Persistence: 0.915300
Step 4  | Model: 0.000758 | Persistence: 0.879786
Step 5  | Model: 0.000048 | Persistence: 0.846905
Step 6  | Model: 0.000015 | Persistence: 0.840060
Step 7  | Model: 0.000041 | Persistence: 0.861919
Step 8  | Model: 0.000131 | Persistence: 0.880470
Step 9  | Model: 0.000013 | Persistence: 0.868886
Step 10 | Model: 0.000428 | Persistence: 0.840375
```

The memory model strongly outperformed persistence on every step.

This demonstrated that the learned dynamics are most useful when the environment actually changes.

---

# 25. Train/Test Split

A model can appear good if evaluated on the same trajectories it trained on.

To test generalization, the dataset was split chronologically:

```text
80% training
20% testing
```

A fresh memory model was trained only on the first 80%.

---

# 26. Held-Out Deterministic Model Result

On unseen data:

```text
Held-out Memory Model MSE: 0.0001033
Held-out Persistence MSE:  0.0011287
```

The deterministic LSTM was roughly:

```text
10.9× better
```

than persistence.

This became the strongest dynamics result in the project.

---

# 27. MDN-RNN

The original World Models architecture uses an MDN-RNN rather than a single deterministic prediction.

MDN means:

```text
Mixture Density Network
```

Instead of predicting one future latent, it predicts multiple possible futures.

For `K = 5` mixtures, the network predicts:

```text
pi     = probability of each mixture
mu     = mean of each possible future
sigma  = uncertainty of each future
```

Shapes:

```text
pi    : [B, T, 5]
mu    : [B, T, 5, 32]
sigma : [B, T, 5, 32]
```

---

# 28. Why Use an MDN?

A deterministic model predicts:

```text
one input -> one future
```

But the real world can be uncertain.

For example:

```text
pedestrian
   |
   +---- crosses road
   |
   +---- stays still
```

A deterministic model may average these outcomes.

An MDN can represent several possible futures separately.

---

# 29. MDN Loss

The MDN is trained using negative log-likelihood.

The objective is:

```text
make the real future likely under the predicted probability distribution
```

rather than:

```text
minimize only point-wise MSE
```

---

# 30. Major MDN Bug — Sigma Explosion

At one point:

```text
Predicted sigma = 1096.633
```

and sampled latent values exploded into the thousands.

The decoded frame became neon green / corrupted.

The problem was:

```python
torch.clamp(
    log_sigma,
    min=7.0,
    max=7.0
)
```

This forced:

```text
log_sigma = 7
```

and therefore:

```text
sigma = exp(7) ≈ 1096.63
```

The fix was:

```python
torch.clamp(
    log_sigma,
    min=-7.0,
    max=7.0
)
```

After retraining, predictions became stable again.

---

# 31. Held-Out MDN Results

The MDN was trained on the same 80/20 split.

Held-out results:

```text
MDN NLL:                -103.70
MDN weighted mean MSE:   0.002194
Persistence MSE:         0.001129
```

The deterministic LSTM was:

```text
0.000103
```

So the MDN point prediction was significantly worse.

---

# 32. Mixture Collapse

The predicted mixture behavior was inspected:

```text
Sigma mean:   0.1285
Sigma median: 0.0212
Sigma min:    0.00091
Sigma max:    3.3956
```

The largest mixture probability averaged:

```text
0.9344
```

meaning one mixture usually received about:

```text
93.4%
```

of the total probability mass.

The five-mixture MDN was therefore behaving almost like a one-mode model.

This is a form of **mixture collapse**.

---

# 33. Most-Likely MDN Component

The most probable component was evaluated separately:

```text
Most-likely component MSE: 0.0011409
```

Final comparison:

| Model | Held-Out MSE |
|---|---:|
| Deterministic LSTM | **0.000103** |
| Persistence | 0.001129 |
| MDN most likely | 0.001141 |
| MDN weighted mean | 0.002194 |

The deterministic model clearly performed best.

---

# 34. Interpretation of the MDN Result

The CarRacing simulator is largely deterministic.

Given:

```text
same state
same action
```

the future is usually very similar.

Therefore, the environment does not strongly require multiple possible futures.

This explains why the MDN tended to put almost all its probability mass on one mixture.

The extra probabilistic complexity did not help this particular dataset.

---

# 35. Stage C — Controller

After validating `V` and `M`, the final component was built.

The controller receives:

```text
z_t = 32-dimensional latent state
h_t = 128-dimensional recurrent memory
```

so the controller input has:

```text
32 + 128 = 160 values
```

The controller outputs:

```text
[steering, throttle, brake]
```

---

# 36. Controller Architecture

The controller is intentionally tiny:

```python
class Controller(nn.Module):
    def __init__(
        self,
        latent_dim=32,
        hidden_dim=128,
        action_dim=3
    ):
        super().__init__()

        self.fc = nn.Linear(
            latent_dim + hidden_dim,
            action_dim
        )

    def forward(self, z, h):
        x = torch.cat([z, h], dim=-1)

        raw_actions = self.fc(x)

        steering = torch.tanh(
            raw_actions[:, 0:1]
        )

        throttle = torch.sigmoid(
            raw_actions[:, 1:2]
        )

        brake = torch.sigmoid(
            raw_actions[:, 2:3]
        )

        return torch.cat(
            [steering, throttle, brake],
            dim=-1
        )
```

---

# 37. Controller Parameter Count

The controller has:

```text
160 inputs
×
3 outputs
=
480 weights

+
3 bias values

=
483 total trainable parameters
```

This tiny parameter count is important because it makes evolutionary optimization feasible.

---

# 38. Controller Output Bug

Initially, `tanh` was accidentally used for all three outputs.

This produced invalid values such as:

```text
brake = -0.3467
```

CarRacing requires:

```text
brake >= 0
```

The fix was:

```text
steering -> tanh
throttle -> sigmoid
brake    -> sigmoid
```

After the fix:

```text
Action: [-0.5979, 0.6260, 0.4993]
```

which is valid.

---

# 39. Full V + M + C Closed Loop

The full system was connected:

![World Models closed-loop architecture](Assests/img2.png)

Because the memory model was trained with:

```text
FRAME_SKIP = 4
```

the controller action was also held for four environment steps.

This kept the timescale consistent between training and deployment.

---

# 40. Initial Controller Performance

Before training the controller:

```text
Episode reward: -55.27
Controller steps: 200
```

This was expected.

The controller weights were still random.

At this stage the purpose was only to verify that the complete closed loop ran without crashing.

---

# 41. Controller Fitness Function

A function was built:

```python
evaluate_controller(parameter_vector)
```

It:

1. Loads 483 candidate parameters into the controller.
2. Runs a CarRacing episode.
3. Uses VAE + memory model + controller at every timestep.
4. Returns total episode reward.

Conceptually:

```text
483 controller parameters
         |
         v
run complete episode
         |
         v
one scalar reward
```

This becomes the controller fitness function.

---

# 42. Why Not Backpropagate Through CarRacing?

The simulator is not a differentiable PyTorch computation graph.

We cannot simply do:

```python
reward.backward()
```

through the environment.

Instead, the controller is optimized using an evolutionary strategy.

---

# 43. CMA-ES

The controller was optimized using:

```text
Covariance Matrix Adaptation Evolution Strategy
```

or:

```text
CMA-ES
```

CMA-ES treats all 483 controller parameters as one vector.

It repeatedly:

```text
generates candidate parameter vectors
        |
        v
evaluates each controller
        |
        v
compares rewards
        |
        v
updates its search distribution
        |
        v
generates better candidates
```

---

# 44. Why Reward Is Negated

CMA-ES is normally a minimizer.

We want:

```text
maximize reward
```

so we use:

```text
fitness = -reward
```

For example:

```text
reward = +100
fitness = -100
```

which is preferred over:

```text
reward = -50
fitness = +50
```

because CMA-ES minimizes fitness.

---

# 45. First CMA-ES Run

Configuration:

```text
20 generations
population size = 8
1 episode per candidate
```

An early run produced:

```text
best reward = 87.24
average reward = -31.67
```

However, when the best candidate was evaluated again:

```text
reward = -19.41
```

This revealed a serious issue:

```text
single-episode fitness was too noisy
```

A controller could appear excellent simply because it received a favorable random track.

---

# 46. Multi-Episode Fitness

The fitness function was changed to average several episodes:

```text
candidate
   |
   +--> episode 1 reward
   +--> episode 2 reward
   +--> episode 3 reward
   |
   v
mean reward
```

The updated CMA-ES setup used:

```text
20 generations
population size = 8
3 episodes per candidate
```

Total approximate training evaluations:

```text
20 × 8 × 3 = 480 episodes
```

---

# 47. Multi-Episode CMA-ES Result

The final training summary was approximately:

```text
best average reward = 20.05
average population reward = -55.44
```

The best candidate was then tested on 10 fresh episodes.

---

# 48. Final Controller Evaluation

Fresh episode rewards:

```text
Episode 1:  -27.34
Episode 2:   30.14
Episode 3:   42.86
Episode 4:   51.29
Episode 5:   46.52
Episode 6:   23.84
Episode 7:  -26.83
Episode 8:  -40.68
Episode 9:  -21.87
Episode 10: -27.34
```

Summary:

```text
Mean:   5.06
Std:   34.93
Best:  51.29
Worst: -40.68
```

The policy clearly improved over the original random controller, but remained unstable across different tracks.

---

# 49. Visual Behavior

A final visual rollout showed the car often continuing forward even after leaving the road.

This suggests the controller learned a crude policy similar to:

```text
"keep moving forward"
```

without learning reliable steering recovery.

This explains the high variance:

```text
some tracks -> positive reward
other tracks -> large failure
```

The controller learned useful behavior, but not a robust universal driving policy.

---

# 50. Why the Controller Was Not Fully Robust

Several factors likely contributed:

## Limited CMA-ES search budget

The controller has:

```text
483 parameters
```

but only:

```text
20 generations
× 8 candidates
```

were used.

This is a relatively small evolutionary search.

---

## No direct steering supervision

The controller is never explicitly told:

```text
road is left -> steer left
road is right -> steer right
```

It only receives episode reward.

Credit assignment is therefore difficult.

---

## Random track variation

Different CarRacing tracks can require substantially different steering behavior.

A policy that works well on one geometry may fail on another.

---

## Very small controller

The controller contains only one linear layer.

This follows the spirit of the original World Models setup, but also limits representational capacity.

---

## Imperfect learned representation

The controller receives:

```text
z_t + h_t
```

rather than raw simulator state.

Any information not preserved by the VAE or recurrent model cannot be used by C.

---

# 51. Major Lessons Learned

## Lesson 1 — Small MSE does not automatically mean good dynamics

The original next-frame task looked excellent numerically only because adjacent states barely changed.

The persistence baseline exposed this immediately.

---

## Lesson 2 — Baselines matter

Always compare learned dynamics against simple alternatives such as:

```text
predict no change
```

Without this baseline, the original model could have been incorrectly interpreted as successful.

---

## Lesson 3 — Data formulation can matter more than architecture

Switching from:

```text
t -> t+1
```

to:

```text
t -> t+4
```

was more important than increasing model complexity.

---

## Lesson 4 — Recursive rollout is much harder than one-step prediction

A model trained only on true latent inputs can drift when its own predictions are recursively fed back.

---

## Lesson 5 — Evaluate dynamic and static regions separately

Persistence naturally dominates static scenes.

A dynamics model is most meaningful when the underlying state actually changes.

---

## Lesson 6 — Always use held-out data

The held-out 80/20 experiment confirmed that the deterministic memory model learned generalizable dynamics instead of only memorizing training trajectories.

---

## Lesson 7 — More complicated is not always better

The MDN-RNN was theoretically more expressive, but performed worse than the deterministic LSTM.

For a mostly deterministic environment, multimodal prediction was unnecessary.

---

## Lesson 8 — Evolutionary optimization is noisy

A candidate achieving one high episode reward does not necessarily represent a good policy.

Multi-episode fitness was essential.

---

# 52. Final Results Summary

## VAE

```text
Input: 96×96×3
Latent dimension: 32
Reconstruction: recognizable but blurry
Status: working
```

---

## Deterministic Memory Model

```text
Hidden size: 128
Prediction horizon: 4 simulator steps
Held-out MSE: 0.0001033
Persistence MSE: 0.0011287
Improvement: ~10.9×
```

Status:

```text
strongest dynamics model in this project
```

---

## MDN-RNN

```text
Mixtures: 5
Held-out weighted mean MSE: 0.002194
Most likely component MSE: 0.001141
Average maximum mixture probability: 0.934
```

Status:

```text
working implementation
but no improvement over deterministic LSTM
```

---

## Controller

```text
Input:
32-dimensional latent
+
128-dimensional memory

Output:
steering
throttle
brake

Parameters:
483
```

Optimization:

```text
CMA-ES
20 generations
population size 8
3 episodes per candidate
```

Fresh 10-episode evaluation:

```text
Mean:   +5.06
Std:    34.93
Best:  +51.29
Worst: -40.68
```

Status:

```text
learned behavior
but not robust across tracks
```

---

# 53. Final Architecture

```text
                     WORLD MODEL
          +------------------------------+
          |                              |
          |     +----------------+       |
RGB x_t ------->| VAE Encoder    |       |
          |     +----------------+       |
          |              |               |
          |              v               |
          |             z_t              |
          |              |               |
          |              v               |
          |     +----------------+       |
action -------->| Memory LSTM    |       |
          |     +----------------+       |
          |              |               |
          |              v               |
          |             h_t              |
          +------------------------------+
                         |
                         |
                  [z_t , h_t]
                         |
                         v
                +----------------+
                | Controller C   |
                +----------------+
                         |
                         v
              [steer, gas, brake]
                         |
                         v
                   CarRacing-v3
                         |
                         v
                 reward + x_(t+1)
```

---

# 54. What Was Actually Learned?

The VAE learned:

```text
a compressed representation of visual observations
```

The memory model learned:

```text
how latent state changes under actions
```

The controller learned:

```text
which combinations of steering, throttle, and brake tend to produce higher reward
```

No explicit road geometry, physics equations, or hand-coded driving rules were given to the models.

---

# 55. What This Project Does NOT Claim

This is a learning implementation, not a state-of-the-art world model.

The project does not claim:

- perfect CarRacing control,
- accurate long-horizon video prediction,
- general physical reasoning,
- robust autonomous driving,
- multimodal world understanding,
- production-level RL performance.

The goal was to understand the mechanism of:

```text
perception -> latent world -> learned dynamics -> action selection
```

by building and debugging each part manually.

---

# 56. Possible Future Improvements

Several natural extensions remain.

### Better data collection

Use:

- more transitions,
- episode IDs,
- explicit done flags,
- trajectories produced by a better driving policy,
- more diverse motion,
- larger temporal horizons.

### Better VAE

Try:

- larger latent dimension,
- perceptual reconstruction losses,
- convolutional residual blocks,
- beta-VAE tuning,
- modern visual encoders.

### Better dynamics training

Try:

- multi-step rollout loss,
- scheduled sampling,
- residual latent prediction,
- transformer dynamics,
- recurrent state-space models.

### Better controller optimization

Try:

- more CMA-ES generations,
- larger population,
- more episodes per candidate,
- reward shaping,
- PPO / SAC / TD3,
- behavioral cloning,
- nonlinear controller architecture.

### Better evaluation

Report:

- mean reward across many seeds,
- confidence intervals,
- rollout error by horizon,
- dynamic vs static state performance,
- latent-space visualization,
- action sensitivity.

---

# 57. Key Conceptual Takeaway

The most important idea from the entire project is:

```text
V = What do I see?

M = What happens if I act?

C = What should I do?
```

A world model does not have to be reinforcement learning itself.

`V` and `M` were trained without task reward.

Reward entered only when optimizing the controller.

The resulting system separates:

```text
representation learning
dynamics learning
decision making
```

into understandable components.

That separation is what made the entire World Models architecture much easier to study, debug, and reason about.

---

# 58. Project Status

```text
[V] Variational Autoencoder                  DONE
[M] Deterministic recurrent dynamics model   DONE
[M] MDN-RNN experiment                       DONE
[C] Controller architecture                  DONE
[C] CMA-ES optimization                      DONE
[V+M+C] Closed-loop CarRacing demo            DONE
```

The simplified World Models pipeline is therefore complete as a learning implementation.

---

# 59. Final Output

The following video shows the final controller running in the `CarRacing-v3` environment:

<video src="Assests/car_racing_world_model.mp4" controls width="720">
  Your browser does not support embedded video. You can
  <a href="Assests/car_racing_world_model.mp4">watch or download the final output here</a>.
</video>

[Watch or download the final output video](Assests/car_racing_world_model.mp4)

This result demonstrates that the complete VAE, memory model, and controller pipeline works end to end. However, the controller was optimized for only 20 CMA-ES generations, so its behavior is not yet robust across all tracks. Computing more generations—with a larger search population and evaluation over more episodes—should produce a stronger and more consistent driving policy. This remains an important part of the project's future scope.
