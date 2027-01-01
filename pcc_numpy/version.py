"""Version of the installed pcc-numpy distribution."""

from . import __version__

version = full_version = __version__
short_version = version.split("+")[0]
release = "dev" not in version and "+" not in version
git_revision = "Unknown"
