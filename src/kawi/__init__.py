"""Kawi: model bahasa & kode kecil untuk Indonesia, dilatih 100% dari nol."""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("kawi")
except PackageNotFoundError:  # paket belum ter-install (mis. clone mentah)
    __version__ = "0.0.0.dev0"
