from .geometry import similarity, compose, invert
from .io import ClipRecord, read_frames, read_manifest, write_manifest
from .predictors import make_dcgnet_predictor, make_oracle_predictor
from .smc.pipeline import SMCConfig, VideoSMC
from .sim.synth import SyntheticVideoDataset, render_clip, source_from_case
from .sim.vessels import procedural_fundus

__version__ = "0.1.0"
