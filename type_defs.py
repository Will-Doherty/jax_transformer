from jaxtyping import Array, Float
from typing import Union
import jax


__all__ = ["Layer", "Matrix", "Float", "Array", "BatchedVector", "Vector", "PRNGKey", "Model"]


Matrix = Float[Array, "n_in n_out"]
BatchedVector = Float[Array, "batch n"]
Vector = Float[Array, "n"]

Layer = dict[str, Union[Matrix, Vector]]
Model = tuple[Layer]

type PRNGKey = jax.Array
