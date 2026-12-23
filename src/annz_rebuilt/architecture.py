"""Model architecture and input/target data framing for the Python app."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

SUPPORTED_ACTIVATIONS = {
    "leaky_relu",
    "relu",
    "tanh",
    "sigmoid",
    "mish",
    "softplus",
    "silu",
}

# "gaussian" (default): a mean and a learned width per target, Gaussian NLL.
# "mixture": n_components Gaussians per target, each with a weight, mean and
# width, for objects that fit more than one answer (mixture NLL).
# "point" (baseline): one value per target, trained with MSE. Kept for
# comparison and health checks.
OUTPUT_MODES = ("gaussian", "mixture", "point")
DEFAULT_OUTPUT_MODE = "gaussian"
# Smallest learned width a Gaussian network can output, in scaled target units
# (1e-3 = 0.1% of the target's training standard deviation). It stops the
# width collapsing towards zero during training.
DEFAULT_SIGMA_FLOOR = 1e-3
# Gaussians per target of a mixture network: enough for two separate answers
# plus one spare for an uneven or wide shape.
DEFAULT_MIXTURE_COMPONENTS = 3
MAX_MIXTURE_COMPONENTS = 10


@dataclass(frozen=True)
class NetworkStructure:
    """Describe network topology without choosing activation functions."""

    input_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    hidden_layers: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_columns", tuple(self.input_columns))
        object.__setattr__(self, "target_columns", tuple(self.target_columns))
        object.__setattr__(
            self, "hidden_layers", tuple(int(size) for size in self.hidden_layers)
        )
        if not self.input_columns or not self.target_columns:
            raise ValueError("Select at least one input and one target variable.")
        if not self.hidden_layers or any(size < 1 for size in self.hidden_layers):
            raise ValueError(
                "Provide at least one hidden layer with one or more neurons."
            )
        selected = (*self.input_columns, *self.target_columns)
        if any(not name.strip() for name in selected):
            raise ValueError("Variable names cannot be blank.")
        if len(set(selected)) != len(selected):
            raise ValueError("Input and target variables must be distinct.")

    def to_config_dict(self) -> dict[str, Any]:
        """Return the activation-independent topology for project records."""
        return {
            "input_columns": list(self.input_columns),
            "target_columns": list(self.target_columns),
            "hidden_layers": list(self.hidden_layers),
        }

    def with_activations(
        self,
        activations: Sequence[str],
        output_mode: str = DEFAULT_OUTPUT_MODE,
        sigma_floor: float = DEFAULT_SIGMA_FLOOR,
        n_components: int = DEFAULT_MIXTURE_COMPONENTS,
    ) -> "Architecture":
        """Create a trainable architecture after activation choices are known."""
        return Architecture(
            self.input_columns,
            self.target_columns,
            self.hidden_layers,
            hidden_activations=tuple(activations),
            output_mode=output_mode,
            sigma_floor=sigma_floor,
            n_components=n_components,
        )


@dataclass(frozen=True)
class Architecture:
    """A trainable network configuration: topology plus one activation per layer.

    hidden_activations[i] is the activation function of hidden layer i, so it
    must have exactly one entry per hidden layer. n_components, the number of
    Gaussians per target, is only used by mixture networks.
    """

    input_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    hidden_layers: tuple[int, ...]
    hidden_activations: tuple[str, ...]
    output_mode: str = DEFAULT_OUTPUT_MODE
    sigma_floor: float = DEFAULT_SIGMA_FLOOR
    n_components: int = DEFAULT_MIXTURE_COMPONENTS

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_columns", tuple(self.input_columns))
        object.__setattr__(self, "target_columns", tuple(self.target_columns))
        object.__setattr__(self, "hidden_layers", tuple(self.hidden_layers))
        if isinstance(self.hidden_activations, str) or self.hidden_activations is None:
            # A bare string such as "tanh" would otherwise become ("t", "a", ...).
            raise ValueError(
                "hidden_activations must be a list with one activation per hidden "
                f"layer, for example ['tanh'], not {self.hidden_activations!r}."
            )
        object.__setattr__(
            self,
            "hidden_activations",
            tuple(str(name).strip().lower() for name in self.hidden_activations),
        )
        object.__setattr__(
            self,
            "output_mode",
            str(self.output_mode or DEFAULT_OUTPUT_MODE).strip().lower(),
        )
        object.__setattr__(self, "sigma_floor", float(self.sigma_floor))
        object.__setattr__(self, "n_components", int(self.n_components))
        self.validate()

    @property
    def n_inputs(self) -> int:
        return len(self.input_columns)

    @property
    def n_outputs(self) -> int:
        return len(self.target_columns)

    @property
    def is_probabilistic(self) -> bool:
        """True when the network predicts a density (Gaussian or mixture)."""
        return self.output_mode in ("gaussian", "mixture")

    @property
    def is_mixture(self) -> bool:
        """True when the network predicts several Gaussians per target."""
        return self.output_mode == "mixture"

    @property
    def n_network_outputs(self) -> int:
        """Width of the final linear layer.

        Per target: 1 value (point), 2 (Gaussian: mean and width) or
        3 x n_components (mixture: weight, mean and width of each Gaussian).
        """
        if self.is_mixture:
            return self.n_outputs * 3 * self.n_components
        return self.n_outputs * (2 if self.is_probabilistic else 1)

    def validate(self) -> None:
        if not self.input_columns:
            raise ValueError("Select at least one input variable.")
        if not self.target_columns:
            raise ValueError("Select at least one target variable.")
        if not self.hidden_layers or any(size < 1 for size in self.hidden_layers):
            raise ValueError(
                "Provide at least one hidden layer with one or more neurons."
            )
        if self.output_mode not in OUTPUT_MODES:
            raise ValueError(f"Unsupported output mode: {self.output_mode}")
        if not 0 < self.sigma_floor < 1:
            raise ValueError("The sigma floor must be between 0 and 1 (scaled units).")
        if self.is_mixture and not 2 <= self.n_components <= MAX_MIXTURE_COMPONENTS:
            raise ValueError(
                "A mixture network needs 2 to "
                f"{MAX_MIXTURE_COMPONENTS} Gaussians per target."
            )
        if len(self.hidden_activations) != len(self.hidden_layers):
            raise ValueError(
                "Provide exactly one activation function per hidden layer."
            )
        unsupported = sorted(
            set(self.hidden_activations).difference(SUPPORTED_ACTIVATIONS)
        )
        if unsupported:
            raise ValueError(
                "Unsupported hidden-layer activations: " + ", ".join(unsupported)
            )
        selected = (*self.input_columns, *self.target_columns)
        if any(not name.strip() for name in selected):
            raise ValueError("Variable names cannot be blank.")
        if len(set(selected)) != len(selected):
            raise ValueError("Input and target variables must be distinct.")

    @staticmethod
    def _validate_data(data: pd.DataFrame, columns: Sequence[str]) -> None:
        missing = [name for name in columns if name not in data.columns]
        if missing:
            raise ValueError("Missing selected variables: " + ", ".join(missing))
        if data.empty:
            raise ValueError("The dataset has no data rows.")
        invalid = []
        for name in columns:
            # pd.to_numeric checks that catalogue values can be interpreted as numbers.
            values = pd.to_numeric(data[name], errors="coerce")
            if values.isna().any() or not values.map(math.isfinite).all():
                invalid.append(name)
        if invalid:
            raise ValueError(
                "Selected variables must contain finite numbers. Check: "
                + ", ".join(invalid)
            )

    def frame_training_data(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return named input and target tables for model training."""
        self._validate_data(data, (*self.input_columns, *self.target_columns))
        inputs = data.loc[:, list(self.input_columns)].apply(
            pd.to_numeric, errors="raise"
        )
        targets = data.loc[:, list(self.target_columns)].apply(
            pd.to_numeric, errors="raise"
        )
        # reset_index(drop=True) gives both tables a clean 0..N-1 row index.
        return inputs.reset_index(drop=True), targets.reset_index(drop=True)

    def frame_prediction_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return only the input variables required for prediction."""
        self._validate_data(data, self.input_columns)
        return (
            data.loc[:, list(self.input_columns)]
            .apply(pd.to_numeric, errors="raise")
            .reset_index(drop=True)
        )

    def to_config_dict(self) -> dict[str, Any]:
        """Return the JSON-ready description stored in checkpoints and files.

        This dictionary is also the architecture part of the checkpoint
        signature, so it must only change when the network itself changes.
        """
        config = {
            "input_columns": list(self.input_columns),
            "target_columns": list(self.target_columns),
            "hidden_layers": list(self.hidden_layers),
            "hidden_activations": list(self.hidden_activations),
            "output_mode": self.output_mode,
        }
        if self.is_probabilistic:
            config["sigma_floor"] = self.sigma_floor
        if self.is_mixture:
            config["n_components"] = self.n_components
        return config

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> "Architecture":
        """Rebuild an architecture saved by to_config_dict."""
        if "hidden_activations" not in config:
            raise ValueError(
                "This architecture was saved by ANNzPlus Python before version "
                "4.0.0 (single 'activation' setting) and can no longer be read. "
                "Retrain the model and save it again."
            )
        missing = [
            key
            for key in (
                "input_columns",
                "target_columns",
                "hidden_layers",
                "output_mode",
            )
            if key not in config
        ]
        if missing:
            raise ValueError(
                "The architecture configuration is missing: " + ", ".join(missing)
            )
        return cls(
            tuple(config["input_columns"]),
            tuple(config["target_columns"]),
            tuple(int(size) for size in config["hidden_layers"]),
            hidden_activations=config["hidden_activations"],
            output_mode=config["output_mode"],
            sigma_floor=config.get("sigma_floor", DEFAULT_SIGMA_FLOOR),
            n_components=config.get("n_components", DEFAULT_MIXTURE_COMPONENTS),
        )

    def to_export_config_dict(self) -> dict[str, Any]:
        """Return the configuration written to exported JSON and saved files."""
        return self.to_config_dict()

    def write_config(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_export_config_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return destination


def architecture_from_selections(
    input_columns: Sequence[str],
    target_columns: Sequence[str],
    hidden_layers: Sequence[int],
    hidden_activations: Sequence[str],
    output_mode: str = DEFAULT_OUTPUT_MODE,
    sigma_floor: float = DEFAULT_SIGMA_FLOOR,
    n_components: int = DEFAULT_MIXTURE_COMPONENTS,
) -> Architecture:
    """Create a validated architecture from UI selections."""
    return Architecture(
        tuple(input_columns),
        tuple(target_columns),
        tuple(int(size) for size in hidden_layers),
        hidden_activations=hidden_activations,
        output_mode=output_mode,
        sigma_floor=sigma_floor,
        n_components=n_components,
    )
