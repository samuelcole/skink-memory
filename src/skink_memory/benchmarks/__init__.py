"""Development-only code that scores skink-memory with HEAMS.

Nothing here is imported by the packaged runtime: `heams` is a `dev`
dependency group member only (see `pyproject.toml`), so a production
install never resolves it.
"""
