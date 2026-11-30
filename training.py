from __future__ import annotations
import jax
import jax.numpy as jnp
from dataclasses import dataclass
from typing import TYPE_CHECKING

from type_defs import *
from model import model_forward


if TYPE_CHECKING:
    from main import TrainingConfig


def sgd_update(model, grads, learning_rate):
    step = lambda m, g: m - learning_rate * g
    return jax.tree.map(step, model, grads)


def cross_entropy_loss(output, target):
    log_probs = jax.nn.log_softmax(output, axis=-1)
    return -jnp.take_along_axis(log_probs, target[..., None], axis=-1).mean()


@jax.jit
def model_loss(model, inputs, targets):
    return cross_entropy_loss(model_forward(model, inputs), targets)


@jax.jit
def train_step(model, inputs, targets, learning_rate):
    loss, gradients = jax.value_and_grad(model_loss)(model, inputs, targets)
    return sgd_update(model, gradients, learning_rate), loss


def evaluate(model, batches):
    return sum(model_loss(model, inputs, targets) for inputs, targets in batches) / len(batches)


def train(model, training_dset, cfg: TrainingConfig, validation_dset=None):
    for i in range(cfg.epochs):
        for j, (inputs, targets) in enumerate(training_dset):
            model, loss = train_step(model, inputs, targets, cfg.learning_rate)
            print(f"epoch = {i}, batch = {j}, loss = {loss:.6f}")
        if validation_dset is not None:
            print(f"epoch = {i}, validation loss = {evaluate(model, validation_dset):.6f}")

    return model

