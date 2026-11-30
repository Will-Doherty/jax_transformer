import jax
import jax.numpy as jnp
import tiktoken

from model import model_forward


@jax.jit
def _next_logits(model, tokens, position):
    return model_forward(model, tokens)[position]


def sample(model, sequence_len=64):
    tokenizer = tiktoken.get_encoding("gpt2")
    history = tokenizer.encode("\n")
    prompt_length = len(history)
    window = min(sequence_len, model["positional_embedding"].shape[0])
    for key in jax.random.split(jax.random.key(0), sequence_len):
        context = history[-window:]
        tokens = jnp.array(context + [0] * (window - len(context)))
        logits = _next_logits(model, tokens, len(context) - 1)
        token = int(jax.random.categorical(key, logits[:tokenizer.n_vocab]))
        history.append(token)
    return tokenizer.decode(history[prompt_length:])
