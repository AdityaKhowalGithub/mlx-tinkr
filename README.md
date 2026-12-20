# MLX Tinkr

Train a small policy or a language model adapter on your own Apple Silicon Mac. Run a forward pass, supply a reward, update the weights and sample again from the same Python process.

I built this while training a bot to play full games of Polytopia. I wanted to ask what happens when two possible moves lead to very different outcomes twenty turns later. The simulator supplies those rewards. MLX Tinkr handles the update.

This independent developer preview covers a subset of [Tinker](https://thinkingmachines.ai/tinker/) workflows locally. It has its own API and uses your Mac's memory and compute. It provides no hosted cluster or serving endpoint. No affiliation with Apple or Thinking Machines.

## First run

Use a native arm64 terminal, Python 3.12, uv, Rust and the Xcode command line tools. The source build compiles a small Rust library linked to Accelerate. The demo uses synthetic features and needs no model download or API key.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install .
mlx-tinkr demo
python examples/online.py
```

The Python import is `macfit`. The demo trains on labels and then rewards. The online example samples actions, observes their rewards and measures greedy performance on a separate set of synthetic contexts.

## One decision, two possible futures

Buying stock costs one unit. If demand is zero, buying loses one. If demand is three, buying earns two. Each input row is a context. The reward columns always mean save and buy, in that order.

```python
import numpy as np
from macfit import Client

policy = Client.from_features(np.zeros((2, 2)), lr=0.04, seed=77)
contexts = np.eye(2, dtype="f")
policy.rl(contexts, [[0, -1], [0, 2]], steps=40)
print(policy.probabilities(contexts).argmax(1))  # [0 1]
```

To generate both outcomes with ForkRL, install the companion project in this environment and run `python examples/forkrl_demo.py`. When you only know the outcome of a sampled action, use `reinforce` with the chosen action and its signed advantage. Filling an unknown reward with zero changes the objective.

## Model support

| Goal | Entry point | Extra installation |
| --- | --- | --- |
| Train from frozen features | `Client.from_features` | Base package |
| Train local Qwen2 or Llama attention adapters | `TrainingClient`, `Datum` | `uv pip install '.[language]'` |
| Learn from repeated prompts with a finite menu | `MenuPolicy` on a fresh `TrainingClient` | Language extra |
| Train an Inkling 2 output or residual adapter | `Client`, `ResidualAdapter` | `uv pip install '.[inkling]'` |

Use a trusted local checkpoint with config, tokenizer and safetensors. The Inkling extra installs a pinned MLX-VLM Git revision. Model weights are separate. For the resident transformer path, the model must fit the memory budget enforced by the client. The training loop is synchronous.

```python
from macfit import Datum, TrainingClient

client = TrainingClient("models/qwen2", layers=2, rank=4)
batch = client.prepare([Datum("The capital of France is", " Paris.")])
print(client.forward_backward(batch))
client.optim_step()
print(client.sample("The capital of France is", max_tokens=4))
```

For complete menu rewards, call `MenuPolicy.update_returns(snapshot, rows)` with one prompt index and full ordered reward vector per decision. For sampled events call `MenuPolicy.update(snapshot, events)`. Each successful update consumes its snapshot. Track actual decisions as well as training loss. Changing probabilities may leave the same action on top.

## Verify

Install Z3 and the language extra, then run `python verify.py`. The suite uses tiny generated models, compares native updates to a float64 reference and checks the algebra in [proofs](proofs/README.md). The claims are about specific operations under stated assumptions. They do not guarantee better rewards or a speed advantage over a hosted service.

See [security and data handling](SECURITY.md) before sharing logs.
