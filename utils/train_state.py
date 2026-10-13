"""NNX training-state and checkpoint utilities retained from jaxrl."""

import functools
import glob
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import flax
import jax
import optax
from flax import nnx
from jax import numpy as jnp
from overrides import override

# Keep the old names available for checkpoints pickled before these types moved.
from utils.nnx_utils import Constant as Constant
from utils.nnx_utils import FrozenState as FrozenState
from utils.nnx_utils import count_params, nonpytree_field

default_filter = nnx.filterlib.All(nnx.Param, lambda path, _: path[0] == "networks")


class TrainState(flax.struct.PyTreeNode):
    """Optimize NNX modules with a cached graph definition.

    Perform the graph traversal only once with nnx.split and store the nnx.GraphDef as a static field. Otherwise,
    nnx.jit would need to traverse the Python object graph to split the module on every call, which is slow.

    NNX also differentiates with respect to all nnx.Params by default, which can be wasteful when maintaining frozen or
    target networks. The default behavior in this TrainState is to compute gradients for all nnx.Params in the model and
    optimize only w.r.t. a 'self.networks' nnx.Dict expected in all models. For further efficiency and flexibility, the
    user can pass in a custom 'filter_fn' that specifies the parameters to compute gradients for and optimize. The
    filter_fn is used to:

    1) Construct a DiffState for nnx.value_and_grad, saving compute from unused gradients.
    2) Initialize the optimizer only with a subset of parameters, saving optimizer state memory and update computations.
        In most cases, simply separating the learnable modules into 'self.networks' is sufficient, but one can also
        pass in a custom filter_fn for more flexibility (e.g., freezing parts of a module).
    """

    step: int
    model_def: nnx.GraphDef = nonpytree_field()
    state: nnx.State
    tx: Any = nonpytree_field()
    opt_state: Any
    loss_fn: Any = nonpytree_field()
    filter_fn: Any = nonpytree_field()
    update_targets_first: bool = nonpytree_field(default=False, kw_only=True)

    @classmethod
    def create(cls, model, tx=None, loss_fn=None, filter_fn=None, update_targets_first=False, **kwargs):
        """Create a new train state."""
        if filter_fn is None:
            filter_fn = default_filter

        model_def, state = nnx.split(model)
        total_params = nnx.state(model, nnx.Param)
        params = nnx.state(model, filter_fn)

        print(f"Total parameter count: {count_params(total_params) / 1_000_000:.{3}f}M parameters.")
        print(f"Learnable parameter count: {count_params(params) / 1_000_000:.{3}f}M parameters.")
        for network_name, network in model.networks.items():
            network_params = nnx.state(network, nnx.Param)
            print(f" {network_name}: {count_params(network_params) / 1_000_000:.{3}f}M parameters.")

        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        if loss_fn is None:
            loss_fn = lambda model, batch: model.total_loss(batch)

        return cls(
            step=0,
            model_def=model_def,
            state=state,
            tx=tx,
            opt_state=opt_state,
            loss_fn=loss_fn,
            filter_fn=filter_fn,
            update_targets_first=update_targets_first,
            **kwargs,
        )

    def compute_update(self, model, batch):
        """Compute gradients and apply the configured optimizer to selected parameters."""
        diff_state = nnx.DiffState(0, self.filter_fn)
        (loss, info), grads = nnx.value_and_grad(self.loss_fn, argnums=diff_state, has_aux=True)(model, batch)
        if hasattr(model, "gradient_metrics"):
            info.update(model.gradient_metrics(grads))
        params = nnx.state(model, self.filter_fn)
        updates, new_opt_state = self.tx.update(grads, self.opt_state, params)
        new_params = optax.apply_updates(params, updates)

        info.update(
            {
                "loss": loss,
                "grad_norm": optax.global_norm(grads),
                "param_norm": optax.global_norm(new_params),
            }
        )
        return new_params, new_opt_state, loss, info

    @functools.partial(jax.jit, donate_argnums=(0,))
    def train_step(self, batch):
        """Apply one training update and return the updated state and metrics."""
        model = nnx.merge(self.model_def, self.state)
        model.train()
        if hasattr(model, "target_networks"):
            model.target_networks.eval()
        new_params, new_opt_state, loss, info = self.compute_update(model, batch)
        # Choose whether targets use the old or newly optimized online parameters.
        if hasattr(model, "target_update") and self.update_targets_first:
            model.target_update()
        nnx.update(model, new_params)
        if hasattr(model, "target_update") and not self.update_targets_first:
            model.target_update()

        new_state = nnx.state(model)

        return self.replace(step=self.step + 1, state=new_state, opt_state=new_opt_state), info

    def update(self, model: nnx.Module):
        """Update an existing model with the current state."""
        nnx.update(model, self.state)


class GradAccTrainState(TrainState):
    """Apply one optimizer update over a leading microbatch axis, where arrays are expected to be of shape (K, B, ...).

    When batches may have unequal masked losses, include a non-negative scalar "grad_weight" to weight the gradients and
    losses before applying the optimizer (default is 1.0). Within a grad accumulation loop, trainable parameters are
    not updated but other mutable states (e.g., RNG counters) are updated.

    It may also be desirable to accumulate gradients locally per-device and only sum them once before
    the optimizer step, especially if cross-device communication is slow (e.g., GPUs without NVLink). To do so,
    set 'axis_name' and use JAX's shard_map inside JIT to enforce that losses and gradients are computed per-device
    without synchronization until the psum in 'compute_update' is called.
    """

    axis_name: str | None = nonpytree_field(default=None, kw_only=True)

    @override
    def compute_update(self, model, batch):
        """Accumulate weighted gradients, normalize, then apply the optimizer once."""
        if self.axis_name is not None:
            rng_keys = nnx.state(model, nnx.RngKey)
            nnx.update(
                model,
                jax.tree.map(lambda key: jax.random.fold_in(key, jax.lax.axis_index(self.axis_name)), rng_keys),
            )
        leaves = jax.tree.leaves(batch)
        num_microbatches = leaves[0].shape[0]
        graph, params, other_state = nnx.split(model, self.filter_fn, ...)
        diff_state = nnx.DiffState(0, self.filter_fn)

        def micro_step(other_state, microbatch):
            """Take a single micro-step and return"""
            model = nnx.merge(graph, params, other_state)
            (loss, info), grads = nnx.value_and_grad(self.loss_fn, argnums=diff_state, has_aux=True)(model, microbatch)
            info = dict(info)
            weight = jax.lax.stop_gradient(jnp.asarray(info.pop("grad_weight", 1.0), dtype=jnp.float32))
            info.pop("loss", None)
            info = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), info)
            grads = jax.tree.map(lambda g: g.astype(jnp.promote_types(g.dtype, jnp.float32)) * weight, grads)
            _, _, other_state = nnx.split(model, self.filter_fn, ...)
            return other_state, grads, jnp.asarray(loss, dtype=jnp.float32) * weight, weight, info

        # Compute the first microstep as the init carry for the scan loop.
        carry = micro_step(other_state, jax.tree.map(lambda x: x[0], batch))

        def accumulate_fn(carry, microbatch):
            """Accumulate updated state and weighted gradients across microbatches."""
            other_state, grads, loss, weight, info = carry
            other_state, new_grads, new_loss, new_weight, new_info = micro_step(other_state, microbatch)
            return (
                other_state,
                jax.tree.map(jnp.add, grads, new_grads),
                loss + new_loss,
                weight + new_weight,
                jax.tree.map(jnp.add, info, new_info),
            ), None

        # Scan through the remaining K - 1 microbatches.
        (other_state, grads, loss, weight, info), _ = jax.lax.scan(
            accumulate_fn, carry, jax.tree.map(lambda x: x[1:], batch)
        )

        # Explicit psum to accumulate gradients across devices.
        if self.axis_name is not None:
            grads, loss, weight = jax.lax.psum((grads, loss, weight), self.axis_name)
            info = jax.lax.pmean(info, self.axis_name)

        denominator = jnp.where(weight > 0, weight, 1.0)
        grads = jax.tree.map(lambda g: g / denominator, grads)
        loss = loss / denominator
        info = jax.tree.map(lambda x: x / num_microbatches, info)
        nnx.update(model, other_state)
        if self.axis_name is not None:
            nnx.update(model, rng_keys)
        if hasattr(model, "gradient_metrics"):
            info.update(model.gradient_metrics(grads))
        updates, new_opt_state = self.tx.update(grads, self.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        info.update(loss=loss, grad_norm=optax.global_norm(grads), param_norm=optax.global_norm(new_params))
        return new_params, new_opt_state, loss, info


class EMATrainState(TrainState):
    """Augments the base TrainState with EMA weight averaging using Crowson's warmup schedule."""

    ema_params: Any
    warmup_start_step: int = 0
    inverse_gamma: float = 1.0
    power: float = 0.75
    min_decay: float = 0.0
    max_decay: float = 0.9999

    @classmethod
    @override
    def create(cls, model, tx=None, loss_fn=None, filter_fn=None, update_targets_first=False, **kwargs):
        """Create training state with a separate copy of parameters for EMA."""
        if filter_fn is None:
            filter_fn = default_filter

        model_def, state = nnx.split(model)
        total_params = nnx.state(model, nnx.Param)
        params = nnx.state(model, filter_fn)

        print(f"Total parameter count: {count_params(total_params) / 1_000_000:.{3}f}M parameters.")
        print(f"Learnable parameter count: {count_params(params) / 1_000_000:.{3}f}M parameters.")
        for network_name, network in model.networks.items():
            network_params = nnx.state(network, nnx.Param)
            print(f" {network_name}: {count_params(network_params) / 1_000_000:.{3}f}M parameters.")

        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        if loss_fn is None:
            loss_fn = lambda model, batch: model.total_loss(batch)

        return cls(
            step=0,
            model_def=model_def,
            state=state,
            tx=tx,
            opt_state=opt_state,
            loss_fn=loss_fn,
            filter_fn=filter_fn,
            update_targets_first=update_targets_first,
            ema_params=jax.tree.map(jnp.copy, params),
            **kwargs,
        )

    def get_decay_step(self):
        """Compute EMA decay step size according to the warmup schedule."""
        step = jnp.maximum(0, self.step - self.warmup_start_step - 1)
        val = 1 - (1 + step / self.inverse_gamma) ** -self.power
        decay = jnp.clip(val, self.min_decay, self.max_decay)
        return jnp.where(step <= 0, 0.0, decay)

    @functools.partial(jax.jit, donate_argnums=(0,))
    @override
    def train_step(self, batch):
        """Apply one training update and return the updated state and metrics."""
        model = nnx.merge(self.model_def, self.state)
        model.train()
        if hasattr(model, "target_networks"):
            model.target_networks.eval()
        new_params, new_opt_state, loss, info = self.compute_update(model, batch)
        # Choose whether targets use the old or newly optimized online parameters.
        if hasattr(model, "target_update") and self.update_targets_first:
            model.target_update()
        nnx.update(model, new_params)
        if hasattr(model, "target_update") and not self.update_targets_first:
            model.target_update()

        new_state = nnx.state(model)

        # Update EMA params.
        decay_step = self.get_decay_step()
        new_ema_params = jax.tree.map(
            lambda old, new: decay_step * old + (1 - decay_step) * new, self.ema_params, new_params
        )

        return self.replace(
            step=self.step + 1,
            state=new_state,
            opt_state=new_opt_state,
            ema_params=new_ema_params,
        ), info

    @override
    def update(self, model):
        """Update an existing model with the EMA params."""
        nnx.update(model, self.state)
        nnx.update(model, self.ema_params)


class EMAGradAccTrainState(EMATrainState, GradAccTrainState):
    """Update EMA once per optimizer step after accumulating weighted microbatch gradients."""


def load_checkpoint(restore_path: str, filename: str) -> tuple[dict, str]:
    """Load one checkpoint from a uniquely matched directory."""
    matched_directories = glob.glob(restore_path)
    assert len(matched_directories) == 1, f"Found {len(matched_directories)} candidates: {matched_directories}"

    checkpoint_path = os.path.join(matched_directories[0], filename)
    with open(checkpoint_path, "rb") as checkpoint_file:
        checkpoint = pickle.load(checkpoint_file)
    return checkpoint, checkpoint_path


def restore_model_state(model: nnx.Module, serialized_state: dict) -> None:
    """Restore serialized state into an existing model."""
    restored_state = flax.serialization.from_state_dict(nnx.state(model), serialized_state)
    nnx.update(model, restored_state)


def save_model(model: nnx.Module, save_dir, epoch: int):
    """Save the model state to a file."""
    state = nnx.state(model)

    save_dict = dict(state=flax.serialization.to_state_dict(state))
    if hasattr(model, "config"):
        save_dict["model_config"] = model.config.to_dict()

    save_path = os.path.join(save_dir, f"params_{epoch}.pkl")
    atomic_pickle_dump(save_dict, save_path)

    print(f"Saved to {save_path}")


def restore_model(model: nnx.Module, restore_path, restore_epoch: int):
    """Restore the model state from a file in-place."""
    checkpoint, checkpoint_path = load_checkpoint(restore_path, f"params_{restore_epoch}.pkl")
    restore_model_state(model, checkpoint["state"])
    print(f"Restored from {checkpoint_path}")


def restore_model_from_trainstate(model: nnx.Module, restore_path: str, restore_epoch: int):
    """Restore model state directly from a full training checkpoint."""
    checkpoint, checkpoint_path = load_checkpoint(restore_path, f"checkpoint_{restore_epoch}.pkl")
    restore_model_state(model, checkpoint["state"])
    restored_step = int(checkpoint["step"])
    print(f"Restored model at step {restored_step} from {checkpoint_path}")
    return restored_step


def atomic_pickle_dump(value, path):
    """Publish a checkpoint only after its complete replacement has been written."""
    directory = os.path.dirname(os.fspath(path)) or "."
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=directory, prefix=".checkpoint_", suffix=".tmp", delete=False
        ) as stream:
            temporary_path = stream.name
            pickle.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def save_trainstate(train_state: TrainState, save_dir, epoch: int):
    """Save the training state to a file."""
    model = nnx.merge(train_state.model_def, train_state.state)
    save_dict = dict(
        step=train_state.step,
        state=flax.serialization.to_state_dict(train_state.state),
        opt_state=flax.serialization.to_state_dict(train_state.opt_state),
    )
    if hasattr(model, "config"):
        save_dict["model_config"] = model.config.to_dict()
    if isinstance(train_state, EMATrainState):
        save_dict["ema_params"] = flax.serialization.to_state_dict(train_state.ema_params)

    save_path = os.path.join(save_dir, f"checkpoint_{epoch}.pkl")
    atomic_pickle_dump(save_dict, save_path)

    print(f"Saved to {save_path}")


def save_latest_trainstate(train_state: TrainState, save_dir: str):
    """Overwrite the rolling recovery checkpoint."""
    latest_checkpoint_directory = os.path.join(save_dir, "latest")
    os.makedirs(latest_checkpoint_directory, exist_ok=True)
    save_trainstate(train_state, latest_checkpoint_directory, 0)


def save_final_trainstate(train_state: TrainState, save_dir: str | os.PathLike[str], step: int) -> None:
    """Save the final full checkpoint and remove the rolling recovery checkpoint safely."""
    save_trainstate(train_state, save_dir, step)
    (Path(save_dir) / "latest" / "checkpoint_0.pkl").unlink(missing_ok=True)


def restore_trainstate(train_state: TrainState, restore_path: str, restore_epoch: int):
    """Restore the full training state, including step count, optimizer state, and EMA params if applicable."""
    # Load checkpoint on CPU for sharded runs, otherwise JAX will load the full optimizer on 1 default device and OOM.
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        checkpoint, checkpoint_path = load_checkpoint(restore_path, f"checkpoint_{restore_epoch}.pkl")
    train_state_dict = dict(
        step=int(checkpoint["step"]),
        state=flax.serialization.from_state_dict(train_state.state, checkpoint["state"]),
        opt_state=flax.serialization.from_state_dict(train_state.opt_state, checkpoint["opt_state"]),
    )
    if isinstance(train_state, EMATrainState):
        if "ema_params" in checkpoint:
            train_state_dict["ema_params"] = flax.serialization.from_state_dict(
                train_state.ema_params, checkpoint["ema_params"]
            )
        else:
            train_state_dict["ema_params"] = jax.tree.map(
                jnp.copy, train_state_dict["state"].filter(train_state.filter_fn)
            )

    print(f"Restored from {checkpoint_path}")

    return train_state.replace(**train_state_dict)
