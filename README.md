# Mini-S4: A Simplified State Space Model Language Model

This project implements a minimal yet functional version of an S4-style State Space Model (SSM) for sequence modeling and character-level language generation.
The implementation trains on the Tiny Shakespeare dataset and produces coherent text using a stacked SSM architecture that mixes structured state transitions, convolutional kernels, and transformer-style residual blocks.

The primary goal of this project is educational: to show how an SSM-based sequence model can be built from first principles and trained end-to-end for autoregressive language modeling.

## What is an SSM?

A State Space Model (SSM) is a structured sequence model defined by the recurrence:

$$
h(t+1) = A h(t) + B u(t)
$$
$$
y(t) = C h(t)
$$

where:
- $u(t)$ is the input at time $t$,
- $h(t)$ is the hidden state,
- $y(t)$ is the output,
- and $A, B, C$ are learned matrices.

SSMs provide a continuous-time interpretation of sequence processing. When discretized and reformulated as a convolution, the recurrence can be computed efficiently in parallel over long sequences. Unlike RNNs, SSMs avoid backpropagation-through-time and instead train through a single convolution kernel.

The kernel is defined as:

$$
K[n] = C A^n B
$$

so the full sequence output becomes a causal convolution:

$$
y = K * u
$$

This makes SSMs both expressive and highly parallelizable.

## What is S4?

S4 (Structured State Space Sequence Model) is a highly optimized SSM that uses:

- a diagonal plus low-rank parameterization of $A$,
- carefully chosen initialization (HiPPO) for long-range memory,
- efficient kernel computations with FFT,
- stable discretization from continuous-time dynamics,
- and transformer-style stacking with residual layers.

S4 introduces long-range memory and stability properties that allow it to outperform Transformers on very long sequence tasks.

This project implements a simplified "Mini-S4" variant focusing on the essential components:

- diagonal state matrix $A$,
- input/output projections $B$ and $C$,
- a discretization method for stability,
- causal kernel generation,
- convolution-based parallel sequence processing,
- recurrent `step()` method for autoregressive inference.

It is not a full S4 implementation, but it captures the core idea: learning a long-range memory kernel through structured state transitions.

**Note:** The model was trained for only 2000 steps. Therefore, it does not possess long-term memory capabilities. This is a very simplified implementation of S4 designed for educational purposes.

## What This Project Implements

This implementation includes:

### A Mini-S4 layer
- Diagonal continuous-time state matrix $A$
- Stable discretization using exponential decay
- Learnable $B$ and $C$ projections
- Kernel generation $K[n] = C A^n B$
- Efficient causal convolution for parallel training
- Recurrent `step()` method for single-token autoregressive inference

### A full S4Block
- LayerNorm
- Mini-S4 layer
- MLP feedforward network
- Residual connections
- Stacked architecture similar to a Transformer block

### A character-level language model
- Token embeddings
- Positional embeddings
- Four stacked S4 blocks
- Output projection to vocabulary logits
- Cross-entropy training objective

### Training pipeline
- Tiny Shakespeare dataset
- AdamW optimizer
- Gradient clipping
- Evaluation loop
- Learning curve plotting

### Autoregressive text generation
- Hidden state carried across layers
- Recurrence using the SSM update
- Sampling using multinomial distribution

This produces a functioning character-level generative model with approximately 0.64M parameters.

## Training Loss Curve

![Training Loss](mini-s4-loss.png)

## Example Generated Text

After training for 2000 steps, the model produces text such as:

```text
The king both in charner sheeps' to
endy the bloody heads, o'er lives, by asking washed
A drown,
What will the gods to be pass, for the us hears CHAREY:
Theren
```

The model demonstrates:
- grammatical structure
- Shakespearean vocabulary
- line and stanza-like formatting
- invented names consistent with the dataset

With additional training and architectural enhancements, coherence improves significantly.

## Project Structure

The full implementation is provided in the Jupyter Notebook: [SSM.ipynb](SSM.ipynb).

- **model implementation**: `MiniS4`, `S4Block`, `S4LanguageModel`
- **training script**: dataset loading, optimizer, loop
- **inference**: autoregressive generation with step-by-step recurrence
- **utilities**: tokenization, decoding, plotting
