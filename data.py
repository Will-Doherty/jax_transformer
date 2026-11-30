import jax.numpy as jnp
import datasets  # huggingface datasets library
from datasets import Dataset
import tiktoken
from type_defs import *


def import_data(dset_name="tiny_shakespeare", split="train"):
    if dset_name == "tiny_shakespeare":
        dset = datasets.load_dataset('karpathy/tiny_shakespeare', revision='refs/pr/2', split=split)
    else:
        raise ValueError("Dataset name not recognised")
    return dset


def process_data(dset: Dataset) -> Float[Array, "n"]:
    tokenizer = tiktoken.get_encoding("gpt2")
    tokens = jnp.array(tokenizer.encode(''.join(dset["text"])), dtype=jnp.int32)
    return tokens


def batch_tokens(tokens, batch_size, sequence_len):
    batch_tokens_count = batch_size * sequence_len
    n = (len(tokens) - 1) // batch_tokens_count * batch_tokens_count
    shape = (-1, batch_size, sequence_len)
    inputs = tokens[:n].reshape(shape)
    targets = tokens[1:n + 1].reshape(shape)
    return jnp.stack((inputs, targets), axis=1)
