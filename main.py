import jax
import jax.numpy as jnp
import argparse
from dataclasses import dataclass

from data import import_data, process_data, batch_tokens
from model import initialize_model
from training import evaluate, train
from inference import sample
from type_defs import *


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.001
    epochs: int = 5
    sequence_len: int = 64
    batch_size: int = 8


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int = 8
    d_model: int = 512
    vocab_size = 50304
    max_seq_len = 128
    attn_head_dim = 64

    def __post_init__(self):
        if self.d_model % self.attn_head_dim != 0:
            raise ValueError("d_model must be divisible by attn_head_dim")

    @property
    def mlp_hidden_dim(self) -> int: 
        return 3 * self.d_model

    @property
    def attn_heads(self) -> int:
        return self.d_model // self.attn_head_dim


@dataclass
class Keys:
    mlp_weight_key: PRNGKey
    mlp_bias_key: PRNGKey

    @classmethod
    def generate(cls, *, n_keys=None, seed=123):
        if n_keys is None:
            raise ValueError("A value for n_keys must be passed")
        key = jax.random.key(seed)
        keys = jax.random.split(key, n_keys)
        return cls(*keys)


def parse_cmdline_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference_only", action="store_true")
    args = parser.parse_args()
    return args


def main():
    model_config = ModelConfig()
    training_config = TrainingConfig()
    keys = Keys.generate(n_keys=2)
    batches = {
        split: batch_tokens(process_data(dataset), training_config.batch_size, training_config.sequence_len)
        for split, dataset in import_data(split=None).items()
    }
    initialized_model = initialize_model(model_config, keys)
    trained_model = train(initialized_model, batches["train"], training_config, validation_dset=batches["validation"])
    print(f"test loss = {evaluate(trained_model, batches['test']):.6f}")
    print(sample(trained_model))


if __name__ == "__main__":
    main()
