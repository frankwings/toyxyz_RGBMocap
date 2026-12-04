"""Run MoCapAnything V2 stages on the ExMR Python with their own overlays."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from mocap.runtime_registry import activate

activate(root, 'exmr')
if sys.argv[1:2] == ['mca2_masks']:
    from mocap.mca2_masks import main
    raise SystemExit(main(sys.argv[2:]))
from mocap.mca2_runtime import activate as overlay, configuration
from mocap.mca2_pipeline import main

raise SystemExit(main(sys.argv[1:], overlay(configuration())))
