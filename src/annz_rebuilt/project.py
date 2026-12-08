"""Create and reopen portable project ZIP files."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import pandas as pd

from .architecture import Architecture

# Version 7 (ANNzPlus Python 4.0.0) stores only per-layer hidden_activations.
# Version 8 (5.0.0): Adam-only checkpoints, output_mode always written, Gaussian
# sigma_floor and training safeguards. Older project ZIPs are rejected clearly.
PROJECT_FORMAT_VERSION = 8
MANIFEST_NAME = "project.json"


@dataclass(frozen=True)
class ProjectArchive:
    """Project configuration, optional source data, reports, and model progress."""

    architecture: dict[str, Any]
    data_preparation: dict[str, Any] | None
    data_source_name: str | None
    data_source_bytes: bytes | None
    data_source_sha256: str | None
    quality_summary: pd.DataFrame | None
    sample_correlations: pd.DataFrame | None
    checkpoint_bytes: bytes | None
    training_history: pd.DataFrame | None
    training_config: dict[str, Any] | None = None
    optimisation_results: pd.DataFrame | None = None
    # Saved candidate-network results (5.7.0): file name -> JSON bytes.
    candidate_results: dict[str, bytes] | None = None


def _candidate_file_name(value: str) -> str:
    """A plain .json file name for the candidates/ folder (no folders)."""
    name = PurePosixPath(value.replace("\\", "/")).name
    if not name.endswith(".json") or name != value or name in {".json"}:
        raise ValueError("A candidate result in the project has an invalid name.")
    return name


def _safe_archive_path(value: str) -> str:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("The project contains an unsafe file path.")
    return normalized


def create_project_zip(
    architecture_config: dict[str, Any],
    *,
    data_preparation_config: dict[str, Any] | None = None,
    data_source_name: str | None = None,
    data_source_bytes: bytes | None = None,
    data_source_sha256: str | None = None,
    quality_summary: pd.DataFrame | None = None,
    sample_correlations: pd.DataFrame | None = None,
    checkpoint_bytes: bytes | None = None,
    training_history: pd.DataFrame | None = None,
    training_config: dict[str, Any] | None = None,
    optimisation_results: pd.DataFrame | None = None,
    candidate_results: dict[str, bytes] | None = None,
) -> bytes:
    """Package settings, optional data, reports, search results, and checkpoint.

    candidate_results: saved candidate-network results (file name -> JSON
    bytes), stored in the candidates/ folder of the ZIP.
    """
    # Raises a clear ValueError for a wrong count or unknown activation name.
    Architecture.from_config_dict(architecture_config)
    if data_source_bytes is not None and data_source_name is None:
        raise ValueError(
            "A data source filename is required when including its contents."
        )
    safe_name = PurePosixPath((data_source_name or "").replace("\\", "/")).name
    if data_source_name is not None and (not safe_name or safe_name in {".", ".."}):
        raise ValueError("The data source filename is invalid.")
    if data_source_bytes is not None:
        data_source_sha256 = hashlib.sha256(data_source_bytes).hexdigest()

    files = {
        "data_source": f"data/{safe_name}" if data_source_bytes is not None else None,
        "quality_summary": "analysis/data_quality_summary.csv"
        if quality_summary is not None
        else None,
        "sample_correlations": "analysis/sample_correlations.csv"
        if sample_correlations is not None
        else None,
        "training_checkpoint": "training/checkpoint.pt"
        if checkpoint_bytes is not None
        else None,
        "training_history": "training/history.csv"
        if training_history is not None
        else None,
        "optimisation_results": "training/optimisation_results.csv"
        if optimisation_results is not None
        else None,
        "candidate_results": [
            f"candidates/{_candidate_file_name(name)}"
            for name in sorted(candidate_results)
        ]
        if candidate_results
        else None,
    }
    manifest = {
        "format_version": PROJECT_FORMAT_VERSION,
        "architecture": architecture_config,
        "data_preparation": data_preparation_config,
        "training_config": training_config,
        "data_source_name": safe_name or None,
        "data_source_sha256": data_source_sha256,
        "files": files,
        "training_checkpoint_included": checkpoint_bytes is not None,
    }

    output = io.BytesIO()
    # Build the project ZIP in memory; each writestr call stores one named file.
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
        if data_source_bytes is not None:
            archive.writestr(files["data_source"], data_source_bytes)
        if quality_summary is not None:
            archive.writestr(
                files["quality_summary"],
                quality_summary.to_csv(index=False, lineterminator="\n"),
            )
        if sample_correlations is not None:
            archive.writestr(
                files["sample_correlations"],
                sample_correlations.to_csv(index=True, lineterminator="\n"),
            )
        if checkpoint_bytes is not None:
            archive.writestr(files["training_checkpoint"], checkpoint_bytes)
        if training_history is not None:
            archive.writestr(
                files["training_history"],
                training_history.to_csv(index=False, lineterminator="\n"),
            )
        if optimisation_results is not None:
            archive.writestr(
                files["optimisation_results"],
                optimisation_results.to_csv(index=False, lineterminator="\n"),
            )
        for name in sorted(candidate_results or {}):
            archive.writestr(f"candidates/{name}", candidate_results[name])
        archive.writestr(
            "README.txt",
            "Galaxy neural-network analysis project\n"
            "project.json stores architecture, data preparation, and training settings.\n"
            "data/ contains the original source when included.\n"
            "analysis/ contains data-quality and exploratory reports.\n"
            "training/ contains model weights, loss history, and optimisation results when available.\n"
            "candidates/ contains one saved result per compared candidate network.\n"
            "Reopen this ZIP in the app to restore the saved configuration.\n",
        )
    return output.getvalue()


def open_project_zip(zip_bytes: bytes) -> ProjectArchive:
    """Read a project ZIP created by ANNzPlus Python 5.0.0 or later (format 8)."""
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as archive:
            names = set(archive.namelist())
            if MANIFEST_NAME not in names:
                raise ValueError("This ZIP has no project.json manifest.")
            # read gets bytes; decode turns UTF-8 bytes into text; json.loads parses text into Python objects.
            manifest = json.loads(archive.read(MANIFEST_NAME).decode("utf-8"))
            version = manifest.get("format_version")
            if isinstance(version, int) and version < PROJECT_FORMAT_VERSION:
                raise ValueError(
                    f"This project ZIP uses format {version}, written by ANNzPlus "
                    "Python before version 5.0.0, and can no longer be opened (it "
                    "may contain legacy vmmin state or the old single 'activation' "
                    "setting). Recreate the project and save it again."
                )
            if version != PROJECT_FORMAT_VERSION:
                raise ValueError("This project uses an unsupported format version.")
            architecture = manifest.get("architecture")
            if not isinstance(architecture, dict):
                raise ValueError("The project has no valid architecture configuration.")
            Architecture.from_config_dict(architecture)
            preparation = manifest.get("data_preparation")
            if preparation is not None and not isinstance(preparation, dict):
                raise ValueError("The project data-preparation settings are invalid.")
            training_config = manifest.get("training_config")
            if training_config is not None and not isinstance(training_config, dict):
                raise ValueError("The project training settings are invalid.")
            files = manifest.get("files", {})
            if not isinstance(files, dict):
                files = {}

            data_path = files.get("data_source") or manifest.get("catalogue_path")
            data_name = manifest.get("data_source_name")
            data_bytes = None
            if data_path is not None:
                if not isinstance(data_path, str):
                    raise ValueError("The project data path is invalid.")
                data_path = _safe_archive_path(data_path)
                if data_path not in names:
                    raise ValueError(
                        "The source data listed in the manifest is missing."
                    )
                data_name = PurePosixPath(data_path).name
                data_bytes = archive.read(data_path)
                expected = manifest.get("data_source_sha256")
                if expected and hashlib.sha256(data_bytes).hexdigest() != expected:
                    raise ValueError(
                        "The source data does not match its recorded checksum."
                    )
            elif data_name is not None and not isinstance(data_name, str):
                raise ValueError("The source data filename in the manifest is invalid.")

            return ProjectArchive(
                architecture=architecture,
                data_preparation=preparation,
                data_source_name=data_name,
                data_source_bytes=data_bytes,
                data_source_sha256=manifest.get("data_source_sha256"),
                quality_summary=_read_csv_member(
                    archive, names, files.get("quality_summary")
                ),
                sample_correlations=_read_csv_member(
                    archive, names, files.get("sample_correlations"), index_col=0
                ),
                checkpoint_bytes=_read_bytes_member(
                    archive, names, files.get("training_checkpoint")
                ),
                training_history=_read_csv_member(
                    archive, names, files.get("training_history")
                ),
                training_config=training_config,
                optimisation_results=_read_csv_member(
                    archive, names, files.get("optimisation_results")
                ),
                candidate_results=_read_candidate_members(
                    archive, names, files.get("candidate_results")
                ),
            )
    except zipfile.BadZipFile as exc:
        raise ValueError("The selected file is not a valid project ZIP.") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The project manifest could not be read.") from exc


def _read_candidate_members(
    archive, names: set[str], paths: Any
) -> dict[str, bytes] | None:
    if not paths:
        return None
    if not isinstance(paths, list):
        raise ValueError("The candidate results listed in the project are invalid.")
    results = {}
    for archive_path in paths:
        if not isinstance(archive_path, str) or not archive_path.startswith(
            "candidates/"
        ):
            raise ValueError("A candidate result path in the project is invalid.")
        safe_path = _safe_archive_path(archive_path)
        name = _candidate_file_name(safe_path[len("candidates/") :])
        if safe_path not in names:
            raise ValueError(f"The project member {safe_path} is missing.")
        results[name] = archive.read(safe_path)
    return results


def _read_bytes_member(archive, names: set[str], archive_path: Any) -> bytes | None:
    if archive_path is None:
        return None
    if not isinstance(archive_path, str):
        raise ValueError("A checkpoint path in the project is invalid.")
    safe_path = _safe_archive_path(archive_path)
    if safe_path not in names:
        raise ValueError(f"The project member {safe_path} is missing.")
    return archive.read(safe_path)


def _read_csv_member(
    archive,
    names: set[str],
    archive_path: Any,
    *,
    index_col: int | None = None,
) -> pd.DataFrame | None:
    if archive_path is None:
        return None
    if not isinstance(archive_path, str):
        raise ValueError("An analysis report path in the project is invalid.")
    safe_path = _safe_archive_path(archive_path)
    if safe_path not in names:
        raise ValueError(f"The project member {safe_path} is missing.")
    return pd.read_csv(io.BytesIO(archive.read(safe_path)), index_col=index_col)
