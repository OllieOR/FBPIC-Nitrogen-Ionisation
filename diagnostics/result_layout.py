"""Render diagnostic sections before publishing them to the study folder."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp


@contextmanager
def staged_results(output):
    """Publish the sections produced by a successful render."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rendering-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        yield stage
        publish_sections(stage, output)


def publish_sections(stage, output):
    output = Path(output)
    if output.is_symlink():
        raise ValueError(f"Results destination is a symbolic link: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        incoming = sorted(stage.iterdir())
        if any((output / entry.name).is_symlink() for entry in incoming):
            raise ValueError(f"Symbolic link in results destination: {output}")
        replaced = [entry.name for entry in incoming if (output / entry.name).exists()]
        saved = []
        installed = []
        previous = Path(mkdtemp(prefix=".publishing-", dir=output.parent))
        try:
            for name in replaced:
                (output / name).rename(previous / name)
                saved.append(name)
            for entry in incoming:
                entry.rename(output / entry.name)
                installed.append(entry.name)
        except (OSError, KeyboardInterrupt):
            try:
                for name in reversed(installed):
                    (output / name).rename(stage / name)
                for name in reversed(saved):
                    (previous / name).rename(output / name)
            except OSError as error:
                raise RuntimeError(f"Could not restore results held at {previous}") from error
            previous.rmdir()
            raise
        else:
            rmtree(previous)


@contextmanager
def output_lock(output):
    descriptor = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def source_path(stage, mode):
    """Keep selection and overlap metadata with the corresponding figures."""
    folder = {
        "selection-check": stage / "00_selection_check",
        "overlap": stage / "09_validation",
        "context": stage,
        "full": stage,
    }[mode]
    folder.mkdir(exist_ok=True)
    return folder / ("context_source.json" if mode == "context" else "source.json")
