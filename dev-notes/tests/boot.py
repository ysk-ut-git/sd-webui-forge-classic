"""Boot the Forge Neo modules on CPU without the UI (the model is mocked by the tests)."""
import os, sys, tempfile
R = os.path.abspath(os.environ.get("FORGE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.argv = ["x", "--cpu", "--data-dir", tempfile.mkdtemp()]
sys.path.insert(0, R); os.chdir(R)
from modules import timer, initialize_util, initialize
from modules_forge.initialization import initialize_forge
initialize_forge()
initialize.imports()
