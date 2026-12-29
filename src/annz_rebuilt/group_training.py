"""Train several networks at the same time: a committee or candidate networks.

A small network keeps a GPU busy for a moment only; most of the time goes into
starting each mini-batch. Here one start computes a mini-batch for all
networks, so a committee takes little longer than a single network.

The networks share the rows and nothing else. Their weights are the rows of one
table, one row per network, and every calculation keeps the rows apart: the
losses are only added up to get all gradients in one call, and the gradient of
such a sum with respect to one network's weights is the gradient of its own
loss. Each network has its own starting weights, input noise, gradient
clipping, Adam memory, learning rate, early stopping and best epoch, exactly as
in train_model. The results differ from training one after another by rounding
only.

Candidate networks may also differ in their activations and layer sizes, as long
as they have the same number of layers. A smaller layer is filled up with zeros
to the size of the largest one, and these extra weights are kept at zero, so
they change nothing.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

from .architecture import Architecture
from .data_preparation import DataPreparation
from .neural_network import (
    _AdamRun,
    _checked_settings,
    _device,
    _gaussian_nll,
    _mixture_nll,
    _torch,
    _training_loss,
    split_output,
)
from .training_data import TrainingData, load_training_data

# The defaults of torch.optim.Adam, which train_model uses.
BETA_1, BETA_2, EPSILON = 0.9, 0.999, 1e-8


class _Group:
    """The weights and Adam memory of several networks as tables on one device.

    They are taken from the runs, which stay on the CPU, and write_back puts
    them there again.
    """

    def __init__(self, runs: Sequence[_AdamRun], data: TrainingData, torch, nn):
        self.runs = runs
        self._data = data
        self._torch = torch
        self._nn = nn
        self._architecture = runs[0].architecture
        self._settings = runs[0].settings
        # Every weight and bias gets the size of the largest one in the group.
        shapes = [[tuple(p.shape) for p in r.model.parameters()] for r in runs]
        self._shapes = [
            tuple(max(sizes) for sizes in zip(*same)) for same in zip(*shapes)
        ]
        self._sizes = [math.prod(shape) for shape in self._shapes]
        self._step = self._memory(runs[0], "step")

        def table(values_of):
            rows = [
                torch.cat(
                    [
                        self._filled_up(value, shape).reshape(-1)
                        for value, shape in zip(values_of(run), self._shapes)
                    ]
                )
                for run in runs
            ]
            return torch.stack(rows).to(data.device)

        self._weights = table(lambda r: [p.detach() for p in r.model.parameters()])
        self._weights.requires_grad_(True)
        self._mean = table(lambda r: self._memory(r, "exp_avg"))
        self._square = table(lambda r: self._memory(r, "exp_avg_sq"))
        self._real = None  # 1 for a network's own weights, 0 for extra ones
        if any(own != shapes[0] for own in shapes):
            self._real = table(
                lambda r: [torch.ones_like(p) for p in r.model.parameters()]
            )
        # Per hidden layer: the blocks of rows with the same activation.
        self._activations = [
            _blocks([run.architecture.hidden_activations[layer] for run in runs])
            for layer in range(len(self._architecture.hidden_layers))
        ]

    def _filled_up(self, value, shape):
        if tuple(value.shape) == shape:
            return value
        larger = self._torch.zeros(shape, dtype=value.dtype)
        larger[tuple(slice(size) for size in value.shape)] = value
        return larger

    def _memory(self, run, name):
        """Adam's memory in a run; zeros before the first update."""
        states = [run.optimizer.state.get(p) for p in run.model.parameters()]
        if name == "step":
            return int(states[0]["step"]) if states[0] else 0
        return [
            state[name] if state else self._torch.zeros_like(p)
            for state, p in zip(states, run.model.parameters())
        ]

    def write_back(self) -> None:
        """Copy the weights and Adam's memory into the runs."""
        torch = self._torch
        tables = torch.stack([self._weights.detach(), self._mean, self._square]).cpu()
        for index, run in enumerate(self.runs):
            parts = tables[:, index].split(self._sizes, dim=1)
            for parameter, part, shape in zip(
                run.model.parameters(), parts, self._shapes
            ):
                own = tuple(slice(size) for size in parameter.shape)
                weights, mean, square = (
                    # Copies, so that a checkpoint does not hold the whole table.
                    values.reshape(shape)[own].clone()
                    for values in part
                )
                with torch.no_grad():
                    parameter.copy_(weights)
                run.optimizer.state[parameter] = {
                    "step": torch.tensor(float(self._step)),
                    "exp_avg": mean,
                    "exp_avg_sq": square,
                }

    def _forward(self, inputs):
        """Raw outputs, the rows of network 1 first, then those of network 2..."""
        count = len(self.runs)
        parts = iter(
            part.reshape(count, *shape)
            for part, shape in zip(
                self._weights.split(self._sizes, dim=1), self._shapes
            )
        )
        if inputs.dim() == 2:
            inputs = inputs.expand(count, *inputs.shape)
        for number, layer in enumerate(self.runs[0].model):
            if isinstance(layer, self._nn.Linear):
                weight, bias = next(parts), next(parts)
                inputs = self._torch.baddbmm(
                    bias.unsqueeze(1), inputs, weight.transpose(1, 2)
                )
                continue
            # Activations work value by value, each on the rows that use it.
            blocks = self._activations[number // 2]
            if len(blocks) == 1:
                inputs = layer(inputs)
            else:
                inputs = self._torch.cat(
                    [
                        self.runs[first].model[number](inputs[first:end])
                        for first, end in blocks
                    ]
                )
        return inputs.reshape(-1, inputs.shape[-1])

    def train_epoch(self, epoch: int) -> list[float]:
        """Show every training row to every network; the mean loss of each."""
        torch, settings, count = self._torch, self._settings, len(self.runs)
        clip = settings["gradient_clip_norm"]
        rates = torch.tensor(
            [run.learning_rate for run in self.runs], dtype=self._weights.dtype
        )
        rates = rates.to(self._data.device).unsqueeze(1)
        losses, batch_rows = [], []
        for x, y in self._data.group_batches(
            shuffle_seed=self._data.preparation.random_seed + epoch,
            noise_seeds=[[run.seed, epoch] for run in self.runs],
        ):
            values = _training_loss(
                self._forward(x),
                y.repeat(count, 1),
                self._architecture,
                self._nn,
                mse_warmup=self.runs[0].is_warmup(epoch),
                beta_nll=settings["beta_nll"],
                reduction="none",
            )
            loss = values.reshape(count, -1).mean(dim=1)
            (gradient,) = torch.autograd.grad(loss.sum(), self._weights)
            with torch.no_grad():
                if self._real is not None:
                    gradient = gradient * self._real
                if clip:
                    norm = torch.linalg.vector_norm(gradient, dim=1, keepdim=True)
                    gradient = gradient * torch.clamp(clip / (norm + 1e-6), max=1.0)
                self._adam_step(gradient, rates)
            losses.append(loss.detach())
            batch_rows.append(len(y))
        if not batch_rows:
            raise ValueError("The training split contains no usable rows.")
        weights = torch.tensor(batch_rows, dtype=torch.float64)
        table = torch.stack(losses).cpu().double() * weights.unsqueeze(1)
        return (table.sum(dim=0) / weights.sum()).tolist()

    def _adam_step(self, gradient, rates) -> None:
        """torch.optim.Adam's update, with a learning rate for each row."""
        self._step += 1
        self._mean.lerp_(gradient, 1 - BETA_1)
        self._square.mul_(BETA_2).addcmul_(gradient, gradient, value=1 - BETA_2)
        size = (self._square.sqrt() / (1 - BETA_2**self._step) ** 0.5).add_(EPSILON)
        self._weights.sub_(rates / (1 - BETA_1**self._step) * self._mean / size)

    def validate(self) -> list[tuple[float | None, float | None]]:
        """(selection score, validation MSE) of every network."""
        torch, architecture, count = self._torch, self._architecture, len(self.runs)
        totals, rows = [], 0
        with torch.no_grad():
            for x, y in self._data.validation_batches():
                raw, target = self._forward(x), y.repeat(count, 1)
                mu, sigma = split_output(raw, architecture)
                squares = torch.square(mu - target)
                if architecture.is_mixture:
                    scores = _mixture_nll(raw, target, architecture, reduction="none")
                elif architecture.is_probabilistic:
                    scores = _gaussian_nll(mu, target, sigma, reduction="none")
                else:
                    scores = squares
                totals.append(
                    torch.stack([scores, squares]).reshape(2, count, -1).sum(dim=2)
                )
                rows += len(y)
        if not rows:
            return [(None, None)] * count
        values = rows * architecture.n_outputs
        score, mse = (torch.stack(totals).cpu().double().sum(dim=0) / values).tolist()
        return list(zip(score, mse))


def _shared_part(architecture: Architecture) -> tuple:
    return (
        architecture.input_columns,
        architecture.target_columns,
        architecture.output_mode,
        architecture.sigma_floor,
        architecture.n_components,
        len(architecture.hidden_layers),
    )


def _blocks(names: Sequence[str]) -> list[tuple[int, int]]:
    """(first, end) of every stretch of equal names."""
    starts = [i for i in range(len(names)) if i == 0 or names[i] != names[i - 1]]
    return list(zip(starts, [*starts[1:], len(names)]))


def train_together(
    source: str | Path | BinaryIO,
    architecture: Architecture | Sequence[Architecture],
    preparation: DataPreparation,
    seeds: Sequence[int],
    *,
    separator: str = ",",
    device: str = "auto",
    on_epoch: Callable[[int, dict], None] | None = None,
    on_round: Callable[[dict[int, dict], dict[int, dict]], None] | None = None,
    resume_states: Sequence[dict] | None = None,
    learning_rate: float | Sequence[float],
    training_data: TrainingData | None = None,
    **training_options,
) -> list[dict]:
    """Train one network per seed, all at once; a train_model result for each.

    architecture and learning_rate may be a list with one item per seed. The
    architectures must agree in everything but the activations and the size of
    the hidden layers. training_data, from load_training_data, saves reading the
    rows again. training_options are those of train_model. on_epoch(index, event) is called
    for every network after every epoch. on_round(states, results) follows once
    per epoch: the state of every network still in training and the result of
    every network that just finished, by index. Those states, given back in
    order as resume_states with the matching seeds, carry on from there.
    """
    count = len(seeds)
    if isinstance(architecture, Architecture):
        architecture = [architecture] * count
    if not isinstance(learning_rate, Sequence):
        learning_rate = [learning_rate] * count
    if not count or len(architecture) != count or len(learning_rate) != count:
        raise ValueError("Give one architecture and learning rate for every seed.")
    if len({_shared_part(item) for item in architecture}) > 1:
        raise ValueError(
            "Networks trained together need the same variables, output and number "
            "of layers."
        )
    settings = [
        _checked_settings(item, preparation, learning_rate=rate, **training_options)
        for item, rate in zip(architecture, learning_rate)
    ]
    torch, nn = _torch()
    data = training_data
    if data is None:
        data = load_training_data(
            source,
            preparation,
            separator=separator,
            device=device,
            noise_columns=settings[0]["input_noise_columns"],
        )
    else:
        data.check(
            preparation, _device(torch, device), settings[0]["input_noise_columns"]
        )
    runs = []
    for index, seed in enumerate(seeds):

        def report(event, index=index):
            if on_epoch:
                on_epoch(index, event)

        runs.append(
            _AdamRun(
                architecture[index],
                preparation,
                settings[index],
                torch=torch,
                model_device=torch.device("cpu"),
                reported_device=data.device,
                seed=int(seed),
                data_location=data.location,
                resume_state=resume_states[index] if resume_states else None,
                on_epoch=report,
            )
        )
    group = _Group(runs, data, torch, nn)
    if not resume_states:
        for run, (score, _) in zip(runs, group.validate()):
            run.start_score(score)

    results: dict[int, dict] = {}
    while True:
        active = [run for run in runs if run.next_epoch is not None]
        if not active:
            break
        if active != group.runs:
            # A network has finished: the others go on without its row.
            group = _Group(active, data, torch, nn)
        losses = group.train_epoch(active[0].next_epoch)
        scores = group.validate()
        group.write_back()
        for run, loss, score in zip(active, losses, scores):
            run.finish_epoch(loss, *score)
        states, finished = {}, {}
        for index, run in enumerate(runs):
            if run.next_epoch is not None:
                states[index] = run.state()
            elif run in active:
                finished[index] = results[index] = run.result()
        if on_round:
            on_round(states, finished)
    return [results[index] for index in range(len(runs))]
