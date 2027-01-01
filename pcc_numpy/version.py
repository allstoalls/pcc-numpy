"""Version of the installed pcc-numpy distribution."""

from . import __version__

version = full_version = __version__
short_version = version.split("a")[0]
release = version == short_version
git_revision = "Unknown"
