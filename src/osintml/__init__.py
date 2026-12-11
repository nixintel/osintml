"""osintml - machine learning tools for OSINT."""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("osintml")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"
