"""Model package for GLCLAP-like components."""

from src.glclap.models.encoders import (
    AudioEncoder,
    AudioEncoderOutput,
    FrozenAudioEncoder,
    FrozenTextEncoder,
    TextEncoder,
    TextEncoderOutput,
    build_encoder_wrappers,
    count_parameters,
    format_parameter_report,
    freeze_module,
)
from src.glclap.models.glclap import (
    GLCLAPBatch,
    GLCLAPForwardOutput,
    GLCLAPModel,
    build_glclap_model,
    build_model_report,
)
from src.glclap.models.losses import (
    GLCLAPLoss,
    GLCLAPLossOutput,
    LearnableTemperature,
    build_glclap_loss,
    compute_global_logits,
    compute_local_logits,
    symmetric_contrastive_loss,
)
from src.glclap.models.projections import (
    ModalityProjectionHeads,
    ProjectionHead,
    build_projection_heads,
    normalize_embeddings,
)

__all__ = [
    "AudioEncoder",
    "AudioEncoderOutput",
    "FrozenAudioEncoder",
    "FrozenTextEncoder",
    "GLCLAPBatch",
    "GLCLAPForwardOutput",
    "GLCLAPLoss",
    "GLCLAPLossOutput",
    "GLCLAPModel",
    "LearnableTemperature",
    "ModalityProjectionHeads",
    "ProjectionHead",
    "TextEncoder",
    "TextEncoderOutput",
    "build_encoder_wrappers",
    "build_glclap_loss",
    "build_glclap_model",
    "build_model_report",
    "build_projection_heads",
    "compute_global_logits",
    "compute_local_logits",
    "count_parameters",
    "format_parameter_report",
    "freeze_module",
    "normalize_embeddings",
    "symmetric_contrastive_loss",
]
