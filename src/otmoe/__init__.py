"""OT-MoE: cross-lingual transfer in Mixture-of-Experts LLMs.

Package layout
--------------
    otmoe.utils        logging, seeding, IO, distributed helpers
    otmoe.config       YAML config files -> argparse defaults
    otmoe.modeling     model / tokenizer / adapter loading, MoE router introspection, middle-band LoRA
    otmoe.data         prompts (shared by training and evaluation), English task SFT data,
                       N-way parallel data, batch samplers
    otmoe.training     generic trainer: English task step + pluggable align step
    otmoe.methods      baselines (MidAlign, Router Steering) and the main method (Nested-OTMoE)
    otmoe.evaluation   XNLI / XQuAD / MMMLU / MT evaluation
"""

__version__ = "0.2.0"
