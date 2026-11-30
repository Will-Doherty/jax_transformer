from __future__ import annotations
import jax
import jax.numpy as jnp
from dataclasses import dataclass
from typing import TYPE_CHECKING

from type_defs import *

if TYPE_CHECKING:
    from main import ModelConfig, Keys


def initialize_layer_norm(cfg: ModelConfig):
    return {"weight": jnp.ones(cfg.d_model), "b_weight": jnp.zeros(cfg.d_model)}


def initialize_attention(key, cfg: ModelConfig):
    heads_key, output_key = jax.random.split(key)
    heads = []
    for head_key in jax.random.split(heads_key, cfg.attn_heads):
        head = {
            name: initialize_weight_matrix(
                projection_key, in_dim=cfg.d_model, out_dim=cfg.attn_head_dim, method="normal"
            )
            for name, projection_key in zip(("query", "key", "value"), jax.random.split(head_key, 3))
        }
        heads.append(head)
    output = initialize_weight_matrix(output_key, in_dim=cfg.d_model, out_dim=cfg.d_model, method="normal")
    return tuple(heads), output


def apply_attention(attention, x):
    heads, output = attention
    positions = jnp.arange(x.shape[-2])
    causal_mask = positions[:, None] >= positions[None, :]
    head_outputs = []
    for head in heads:
        query = x @ head["query"]
        key = x @ head["key"]
        value = x @ head["value"]
        scores = (query @ key.swapaxes(-1, -2)) / jnp.sqrt(query.shape[-1])
        weights = jax.nn.softmax(jnp.where(causal_mask, scores, -jnp.inf), axis=-1)
        head_outputs.append(weights @ value)
    return jnp.concatenate(head_outputs, axis=-1) @ output


def apply_layer_norm(x, weight, b_weight):
    centered = x - jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    return centered * jax.lax.rsqrt(variance + 1e-5) * weight + b_weight


def relu(x):
    return jax.nn.relu(x)


def initialize_weight_matrix(key, *, in_dim, out_dim, method) -> Matrix:
    if method == "kaiming":
        weight_matrix = jax.random.normal(key, (in_dim, out_dim)) * jnp.sqrt(2 / in_dim)
    elif method == "normal":
        weight_matrix = jax.random.normal(key, (in_dim, out_dim)) * jnp.sqrt(0.02)
    else:
        raise NotImplementedError("Choose a different initialization scheme")
    return weight_matrix



def initialize_bias_vector(key, *, dim):
    return jnp.zeros(dim)


def initialize_mlp(cfg: ModelConfig, keys) -> dict:
    return {
        "weights_0": initialize_weight_matrix(keys[0], in_dim=cfg.d_model, out_dim=cfg.mlp_hidden_dim, method="kaiming"),
        "bias_0": initialize_bias_vector(keys[1], dim=cfg.mlp_hidden_dim),
        "weights_1": initialize_weight_matrix(keys[2], in_dim=cfg.mlp_hidden_dim, out_dim=cfg.d_model, method="kaiming"),
    }


def initialize_model(cfg: ModelConfig, keys: Keys) -> dict:
    token_key, position_key, mlp_key, attention_key = jax.random.split(keys.mlp_weight_key, 4)
    weight_keys = jax.random.split(mlp_key, (cfg.n_layers, 2))
    bias_keys = jax.random.split(keys.mlp_bias_key, cfg.n_layers)
    attention_keys = jax.random.split(attention_key, cfg.n_layers)

    return {
        "token_embedding": initialize_embedding(token_key, in_dim=cfg.vocab_size, out_dim=cfg.d_model),
        "positional_embedding": initialize_embedding(position_key, in_dim=cfg.max_seq_len, out_dim=cfg.d_model),
        "layers": tuple(
            {
                "attention_norm": initialize_layer_norm(cfg),
                "attention": initialize_attention(layer_key, cfg),
                "mlp_norm": initialize_layer_norm(cfg),
                "mlp": initialize_mlp(cfg, (input_key, bias_key, output_key)),
            }
            for (input_key, output_key), bias_key, layer_key in zip(weight_keys, bias_keys, attention_keys)
        ),
        "final_norm": initialize_layer_norm(cfg),
    }


def feedforward_layer(W: Matrix, b: Vector, x: BatchedVector) -> Vector:
    """
    Performs a single-layer forward pass in a feedforward network.

    Parameters
    ----------
    W: weight matrix
    b: bias vector
    x: input vector
    """
    return x @ W + b


def mlp_forward(mlp_layer: Layer, x: BatchedVector):
    x = feedforward_layer(mlp_layer["weights_0"], mlp_layer["bias_0"], x)
    x = relu(x) 
    x = x @ mlp_layer["weights_1"]
    return x


def layer_forward(layer, x):
    normalized = apply_layer_norm(x, **layer["attention_norm"])
    x = x + apply_attention(layer["attention"], normalized)
    normalized = apply_layer_norm(x, **layer["mlp_norm"])
    return x + mlp_forward(layer["mlp"], normalized)


def initialize_embedding(key, *, in_dim, out_dim) -> Matrix:
    return jax.random.normal(key, (in_dim, out_dim)) * jnp.sqrt(1 / out_dim)


def apply_token_embedding(embedding, tokens):
    return embedding[tokens]


def apply_positional_embedding(embedding, x, positions):
    return x + embedding[positions]


def model_forward(model, x, positions=None):
    if positions is None:
        positions = jnp.arange(x.shape[-1])
    x = apply_token_embedding(model["token_embedding"], x)
    x = apply_positional_embedding(model["positional_embedding"], x, positions)
    for layer in model["layers"]:
        x = layer_forward(layer, x)
    x = apply_layer_norm(x, **model["final_norm"])
    return x @ model["token_embedding"].T
