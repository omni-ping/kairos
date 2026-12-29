#[cfg(any(feature = "sdd", feature = "gemini-direct"))]
pub(crate) mod rubric;
use super::*;
#[cfg(feature = "sdd")]
pub use rubric::DEFAULT_MAX_AUDIO_TAIL_MS;
#[cfg(feature = "sdd")]
mod sdd;
#[cfg(feature = "sdd")]
pub use sdd::*;

pub(crate) fn prediction(
    spec: &DecisionModelSpec,
    i: &DecisionInput,
    distribution: DecisionDistribution,
    latency_ms: u64,
) -> PredictionRecord {
    let modality = match spec.required_evidence {
        EvidenceRequirement::TextOnly => EvidenceModality::TextOnly,
        EvidenceRequirement::AudioOnly => EvidenceModality::AudioOnly,
        EvidenceRequirement::Multimodal => EvidenceModality::Multimodal,
    };
    PredictionRecord {
        model_id: spec.model_id.clone(),
        model_version: spec.model_version.clone(),
        question_version: spec.question_version.clone(),
        modality,
        schema: i.schema,
        distribution,
        latency_ms,
        is_shadow: false,
        snapshot_id: i.token.snapshot_id,
    }
}

#[cfg(any(feature = "sdd", feature = "onnx", feature = "gemini-direct"))]
pub(crate) fn tail(
    i: &DecisionInput,
    store: &dyn AudioStore,
    limit: u64,
) -> Result<Vec<i16>, PortError> {
    let s = i
        .evidence
        .audio_span
        .as_ref()
        .ok_or_else(|| PortError::InvalidInput("missing audio".into()))?;
    let ms = i.evidence.max_audio_tail_ms.unwrap_or(limit).min(limit);
    let start = SampleIndex(
        s.end()
            .0
            .saturating_sub(ms.saturating_mul(16))
            .max(s.start().0),
    );
    if start == s.end() {
        return Err(PortError::InvalidInput("empty audio".into()));
    }
    store.read_pcm_i16(
        &AudioSpan::new(s.stream_id.clone(), s.epoch, start, s.end()).map_err(backend)?,
    )
}

pub struct FixedSilenceDecision {
    threshold_ms: u64,
    spec: DecisionModelSpec,
}
impl FixedSilenceDecision {
    pub fn new(threshold_ms: u64) -> Self {
        Self {
            threshold_ms,
            spec: DecisionModelSpec {
                model_id: "fixed-silence".into(),
                model_version: threshold_ms.to_string(),
                question_version: "v1".into(),
                required_evidence: EvidenceRequirement::TextOnly,
                supported_schemas: vec![DecisionSchema::TurnAction],
            },
        }
    }
}
#[async_trait]
impl TurnDecisionPort for FixedSilenceDecision {
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        _: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        check(cancel)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(PortError::InvalidInput("expected turn action".into()));
        }
        let p = f64::from(i.timing.silence_ms >= self.threshold_ms);
        Ok(prediction(
            &self.spec,
            i,
            DecisionDistribution::TurnAction(
                TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend)?,
            ),
            0,
        ))
    }
}
