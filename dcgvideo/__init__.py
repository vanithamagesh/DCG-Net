"""dcgvideo: Monte Carlo methods for vessel segmentation and venous-pulsation analysis in handheld fundus video.

  sim/   Monte Carlo synthesis of labelled video from still images (camera motion, optics, venous pulsation)
  smc/   annealed particle-filter registration and uncertainty-weighted fusion of per-frame vessel maps
  svp/   vein-width series near the optic disc, Monte Carlo permutation test, SVP probability
"""
from .geometry import similarity, compose, invert
from .io import ClipRecord, read_frames, read_manifest, write_manifest
from .predictors import make_dcgnet_predictor, make_oracle_predictor
from .smc.pipeline import SMCConfig, VideoSMC
from .sim.synth import SyntheticVideoDataset, render_clip, source_from_case
from .sim.vessels import procedural_fundus

__version__ = "0.1.0"
