import ctypes
import pathlib
import platform
from dataclasses import dataclass


# Platform-specific shared library extension
SO_EXT = {"Linux": "so", "Darwin": "dylib", "Windows": "dll"}.get(platform.system())
if SO_EXT is None:
    raise RuntimeError("Unsupported OS or platform type")


def _candidate_lib_paths() -> list[pathlib.Path]:
    """Return likely shared-library locations for standard uv/pip installs."""
    lib_name = f"libtide_C.{SO_EXT}"
    module_dir = pathlib.Path(__file__).resolve().parent
    candidates = [
        module_dir / lib_name,  # Most common: package directory
        module_dir / "tide" / lib_name,  # Nested package layout
        module_dir.parent / "tide.libs" / lib_name,  # Wheel external libs
    ]

    # Keep discovery order while removing duplicates.
    return list(dict.fromkeys(candidates))


@dataclass(slots=True)
class _BackendRuntime:
    dll: ctypes.CDLL | None
    lib_path: pathlib.Path
    probed: bool
    use_openmp: bool


_runtime = _BackendRuntime(
    dll=None,
    lib_path=pathlib.Path(__file__).resolve().parent / f"libtide_C.{SO_EXT}",
    probed=False,
    use_openmp=False,
)

USE_OPENMP = False


def _load_backend_once() -> None:
    global USE_OPENMP
    if _runtime.probed:
        return
    _runtime.probed = True

    for candidate in _candidate_lib_paths():
        if not candidate.exists():
            continue
        try:
            _runtime.dll = ctypes.CDLL(str(candidate))
            _runtime.lib_path = candidate
            break
        except OSError:
            continue

    _runtime.use_openmp = _runtime.dll is not None and hasattr(
        _runtime.dll, "omp_get_num_threads"
    )
    USE_OPENMP = _runtime.use_openmp


def is_backend_available() -> bool:
    """Check if the C/CUDA backend is available."""
    _load_backend_once()
    return _runtime.dll is not None


def get_dll() -> ctypes.CDLL:
    """Get the loaded DLL, raising an error if not available."""
    _load_backend_once()
    if _runtime.dll is None:
        raise RuntimeError(
            f"C/CUDA backend not available. Please compile the library first. "
            f"Expected library at: {_runtime.lib_path}"
        )
    return _runtime.dll


def get_library_path() -> pathlib.Path:
    """Return the resolved shared library path."""
    _load_backend_once()
    return _runtime.lib_path


def cuda_build_arches() -> str | None:
    """Return the CUDA arch list the backend was compiled for, if available."""
    _load_backend_once()
    if _runtime.dll is None or not hasattr(_runtime.dll, "tide_cuda_arches"):
        return None
    func = _runtime.dll.tide_cuda_arches
    func.restype = ctypes.c_char_p
    value = func()
    if not value:
        return None
    return value.decode("utf-8", errors="replace")
