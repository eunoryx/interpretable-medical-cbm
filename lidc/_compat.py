"""Import pylidc in the project environment without downgrading setuptools: pylidc 0.2.3 only uses
pkg_resources.resource_filename to locate its bundled pylidc.sqlite. Register a minimal stand-in
(only if the real pkg_resources is missing), and keep pylidc's DICOM root at our streaming folder."""
import importlib.util
import os
import sys
import types


def _resource_filename(package, name):
    spec = importlib.util.find_spec(package)
    return os.path.join(list(spec.submodule_search_locations)[0], name)


try:
    import pkg_resources  # noqa: F401
except ModuleNotFoundError:
    m = types.ModuleType("pkg_resources")
    m.resource_filename = _resource_filename
    sys.modules["pkg_resources"] = m

import warnings
warnings.filterwarnings("ignore", message=".*declarative_base.*")
import pylidc as pl  # noqa: E402
