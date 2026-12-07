"""Test configuration: cerberjax has no default precision or device, so the test session chooses them here, before
any test module imports the package (whose modules import cerberjax physics modules): double precision on the CPU,
unless CERBERJAX_PRECISION and CERBERJAX_DEVICE are set in the environment."""
from cerberjax import configuration

if configuration.get_precision() is None:
    configuration.set_precision("double")
if configuration.get_device() is None:
    configuration.set_device("cpu")
