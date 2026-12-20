"""Pluggable white-box attention & representation steering laboratory."""

from __future__ import annotations

from neuropolis.attention_steering.additive_span import AdditiveSpanBiasPlugin
from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.controls import (
    AdjacentConceptControlPlugin,
    PlaceboOrthogonalControlPlugin,
    RepEControlPlugin,
    ShuffledLambdaControlPlugin,
    SignFlipControlPlugin,
    compute_derangement,
)
from neuropolis.attention_steering.iti import ITISteeringPlugin
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.pasta import (
    PASTASteeringPlugin,
    compute_manual_pasta_renormalization,
)
from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
from neuropolis.attention_steering.repe import (
    UNIFIED_APPRAISAL_CUE,
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
    build_adjacent_concept_dataset,
    build_disjoint_steering_vector_dataset,
    build_multidomain_probe_dataset,
    build_secondary_ood_probe_dataset,
)
from neuropolis.attention_steering.residual_pooler import (
    PooledLayerResiduals,
    Stage1ResidualPooler,
)
from neuropolis.attention_steering.shadow_measure import ShadowAttentionMeasurer

__all__ = [
    "UNIFIED_APPRAISAL_CUE",
    "AdditiveSpanBiasPlugin",
    "AdjacentConceptControlPlugin",
    "CompositeSteeringPipeline",
    "DisjointRepEArtifacts",
    "DynamicPASTASteeringPlugin",
    "EndogenousRepEPlugin",
    "ITISteeringPlugin",
    "NoOpSteeringPlugin",
    "PASTASteeringPlugin",
    "PlaceboOrthogonalControlPlugin",
    "PooledLayerResiduals",
    "RepEControlPlugin",
    "ShadowAttentionMeasurer",
    "ShuffledLambdaControlPlugin",
    "SignFlipControlPlugin",
    "Stage1ResidualPooler",
    "build_adjacent_concept_dataset",
    "build_disjoint_steering_vector_dataset",
    "build_multidomain_probe_dataset",
    "build_secondary_ood_probe_dataset",
    "compute_derangement",
    "compute_manual_pasta_renormalization",
]
