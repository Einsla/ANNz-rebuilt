"""Put off loading a big library until it is first used.

The web app only needs pandas once it reads a catalogue or a table, but
loading pandas takes about a second on a typical Windows PC. ``defer("pandas")``
puts a stand-in into ``sys.modules`` so that ``import pandas as pd`` in the
app's modules is instant; the real library loads the first time anything
uses ``pd.something`` (or when ``load(...)`` is called, which the app does in
the background once the page is showing).

This is used only when the app is started with ``python -m annz_rebuilt.webapp``
(see ``__main__.py``). Tests and scripts that import the package directly get
the real libraries as usual.
"""

from __future__ import annotations

import importlib
import sys
import threading
import types


class _Deferred(types.ModuleType):
    """A stand-in module that loads the real one on first use.

    Modules that ran ``import pandas as pd`` before the real library was
    loaded keep this stand-in as ``pd``, so it passes every attribute on to
    the real module. A lock makes sure two threads never load it twice.
    """

    def __init__(self, name: str):
        super().__init__(name)
        self.__dict__["_lock"] = threading.Lock()
        self.__dict__["_real"] = None

    def _load(self) -> types.ModuleType:
        real = self.__dict__["_real"]
        if real is not None:
            return real
        with self.__dict__["_lock"]:
            real = self.__dict__["_real"]
            if real is None:
                # Take the stand-in out so the import below runs for real.
                if sys.modules.get(self.__name__) is self:
                    del sys.modules[self.__name__]
                real = importlib.import_module(self.__name__)
                self.__dict__["_real"] = real
            return real

    def __getattr__(self, attribute: str):
        return getattr(self._load(), attribute)

    def __dir__(self):
        return dir(self._load())


def defer(name: str) -> None:
    """Make ``import name`` instant; the library loads when first used."""
    if name not in sys.modules:
        sys.modules[name] = _Deferred(name)


def load(name: str) -> None:
    """Load a deferred library now (does nothing if it is already loaded)."""
    module = sys.modules.get(name)
    if isinstance(module, _Deferred):
        module._load()
    else:
        importlib.import_module(name)


def is_loaded(name: str) -> bool:
    """True once the real library is in memory."""
    module = sys.modules.get(name)
    if isinstance(module, _Deferred):
        return module.__dict__["_real"] is not None
    return module is not None
