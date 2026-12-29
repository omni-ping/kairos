use crate::{
    EnsembleDecisionAdapter,
    decorators::{Model, probs},
    invalid,
};
use EvidenceRequirement::*;
use async_trait::async_trait;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;
/// Advisory only. Preserve the transcript and raw diagnostics for the decider.
pub fn whisper_hallucination_risk(d: &SttDiagnostics) -> bool {
    d.compression_ratio.is_some_and(|ratio| ratio > 2.4)
        || (d.no_speech_prob.is_some_and(|prob| prob > 0.6)
            && d.avg_logprob.is_some_and(|logprob| logprob < -1.0))
}

type Stt = Arc<dyn BatchSttPort>;
pub struct FixedSilenceWorkflow {
    pub stt: Option<Stt>,
}
pub struct SequentialWorkflow {
    pub stt: Stt,
    pub decision: Model,
}
pub struct ParallelAudioWorkflow {
    pub stt: Stt,
    pub decision: Model,
    pub early_ignore_threshold: f64,
}
pub struct CascadeWorkflow {
    pub tier1: Model,
    pub tier2: Model,
    pub stt: Option<Stt>,
    pub high_confidence_threshold: f64,
    pub max_entropy: f64,
}
/// Only a confident Wait can skip tier 2, which verifies whether to ignore speech.
pub struct WaitOnlyCascadeWorkflow {
    pub tier1: Model,
    pub tier2: Model,
    pub stt: Option<Stt>,
    pub high_confidence_threshold: f64,
    pub max_entropy: f64,
}
pub struct HybridWorkflow {
    pub inner: Arc<dyn WorkflowStrategy>,
}
#[async_trait]
impl WorkflowStrategy for HybridWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        self.inner.evaluation_stt()
    }
    fn workflow_id(&self) -> &str {
        "W5-hybrid"
    }
    fn commit_stt(&self) -> Option<&dyn BatchSttPort> {
        self.inner.commit_stt()
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        self.inner.execute_evaluation(input, store, cancel).await
    }
}
pub enum MultimodalFusionWorkflow {
    Single {
        stt: Stt,
        decision: Model,
    },
    /// Members must be ordered audio, text.
    Dual {
        stt: Stt,
        ensemble: EnsembleDecisionAdapter,
    },
}

#[derive(Default)]
struct Evaluation {
    text: Option<TranscriptRevision>,
    predictions: Vec<PredictionRecord>,
    failures: Vec<(InferenceStage, String)>,
}
impl Evaluation {
    fn finish(mut self, result: Result<PredictionRecord, PortError>) -> EvaluationOutput {
        match result {
            Ok(p) => self.predictions.push(p),
            Err(e) => self
                .failures
                .push((InferenceStage::Decision, e.to_string())),
        }
        EvaluationOutput {
            transcript: self.text,
            predictions: self.predictions,
            failures: self.failures,
        }
    }
    fn failed_stt(mut self, e: PortError) -> EvaluationOutput {
        self.failures.push((InferenceStage::Stt, e.to_string()));
        EvaluationOutput {
            transcript: self.text,
            predictions: self.predictions,
            failures: self.failures,
        }
    }
}
struct Request<'a> {
    input: &'a DecisionInput,
    store: &'a dyn AudioStore,
    cancel: &'a CancellationToken,
}
impl Request<'_> {
    async fn transcribe(
        &self,
        stt: &Stt,
        c: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        let span = self
            .input
            .evidence
            .audio_span
            .as_ref()
            .ok_or_else(|| invalid("missing STT audio"))?;
        // Later rungs of an unchanged pause already carry the transcript of this exact span.
        if let Some(t) = &self.input.evidence.transcript
            && &t.covered_audio == span
        {
            return Ok(t.clone());
        }
        if let Some(pending) = crate::session::matching_stt(stt, span, &self.input.token) {
            return tokio::select! {biased;
                _=c.cancelled()=>Err(PortError::Cancelled),
                result=pending=>result,
            };
        }
        stt.transcribe(span, self.store, &SttOptions::default(), c)
            .await
    }
    async fn decide(
        &self,
        model: &Model,
        mode: EvidenceRequirement,
        text: Option<&TranscriptRevision>,
    ) -> Result<PredictionRecord, PortError> {
        if model.spec().required_evidence != mode
            || !model.spec().supported_schemas.contains(&self.input.schema)
        {
            return Err(invalid("incompatible decision model"));
        }
        let mut i = self.input.clone();
        if let Some(t) = text {
            tracing::debug!(
                hallucination_risk = whisper_hallucination_risk(&t.diagnostics),
                snapshot = i.token.snapshot_id.0,
                "checked STT diagnostics"
            );
        }
        i.evidence.transcript = text.cloned();
        if mode == TextOnly {
            i.evidence.audio_span = None;
        }
        validate_evidence(model.spec(), &i.evidence)?;
        model.evaluate(&i, self.store, self.cancel).await
    }
    async fn sequential(
        &self,
        mut out: Evaluation,
        stt: Option<&Stt>,
        m: &Model,
        mode: EvidenceRequirement,
    ) -> EvaluationOutput {
        if mode != AudioOnly && out.text.is_none() {
            let Some(stt) = stt else {
                return out.failed_stt(invalid("missing STT"));
            };
            if mode == Multimodal {
                let child = self.cancel.child_token();
                let stt_fut = async {
                    self.transcribe(stt, &child)
                        .await
                        .inspect_err(|_| child.cancel())
                };
                let audio_fut = async {
                    let _ = m.prefetch_audio(self.input, self.store, &child).await;
                };
                let (text, ()) = tokio::join!(stt_fut, audio_fut);
                match text {
                    Ok(t) => out.text = Some(t),
                    Err(e) => return out.failed_stt(e),
                }
            } else {
                match self.transcribe(stt, self.cancel).await {
                    Ok(t) => out.text = Some(t),
                    Err(e) => return out.failed_stt(e),
                }
            }
        }
        let p = self.decide(m, mode, out.text.as_ref()).await;
        out.finish(p)
    }
}
#[async_trait]
impl WorkflowStrategy for FixedSilenceWorkflow {
    fn workflow_id(&self) -> &str {
        "W0"
    }
    fn commit_stt(&self) -> Option<&dyn BatchSttPort> {
        self.stt.as_deref()
    }
    async fn execute_evaluation(
        &self,
        _: &DecisionInput,
        _: &dyn AudioStore,
        _: &CancellationToken,
    ) -> EvaluationOutput {
        Evaluation::default().finish(Err(invalid("W0 requires fixed silence policy")))
    }
}
#[async_trait]
impl WorkflowStrategy for SequentialWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        Some(self.stt.clone())
    }
    fn workflow_id(&self) -> &str {
        "W1"
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        Request {
            input,
            store,
            cancel,
        }
        .sequential(
            Evaluation::default(),
            Some(&self.stt),
            &self.decision,
            TextOnly,
        )
        .await
    }
}
#[async_trait]
impl WorkflowStrategy for ParallelAudioWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        Some(self.stt.clone())
    }
    fn workflow_id(&self) -> &str {
        "W2"
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        let r = Request {
            input,
            store,
            cancel,
        };
        let child = cancel.child_token();
        let stt = r.transcribe(&self.stt, &child);
        let decision = r.decide(&self.decision, AudioOnly, None);
        tokio::pin!(stt, decision);
        let mut out = Evaluation::default();
        let (text, p) = tokio::select! {
            biased;
            t = &mut stt => (t, decision.await),
            p = &mut decision => {
                if let Ok(record) = &p
                    && let DecisionDistribution::TurnAction(d) = record.distribution
                    && d.ignore >= self.early_ignore_threshold
                {
                    child.cancel();
                    return out.finish(p);
                }
                (stt.await, p)
            }
        };
        match text {
            Ok(t) => out.text = Some(t),
            Err(e) => out.failures.push((InferenceStage::Stt, e.to_string())),
        }
        out.finish(p)
    }
}
#[async_trait]
impl WorkflowStrategy for CascadeWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        self.stt.clone()
    }
    fn workflow_id(&self) -> &str {
        "W3"
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        let r = Request {
            input,
            store,
            cancel,
        };
        r.cascade(self.stt.as_ref(), &self.tier1, &self.tier2, |p| {
            let entropy = match p.distribution {
                DecisionDistribution::TurnAction(d) => d.entropy(),
                DecisionDistribution::BargeInAction(d) => d.entropy(),
            };
            probs(p).into_iter().fold(0., f64::max) >= self.high_confidence_threshold
                && entropy <= self.max_entropy
        })
        .await
    }
}
fn confident_wait(distribution: DecisionDistribution, threshold: f64, max_entropy: f64) -> bool {
    matches!(distribution, DecisionDistribution::TurnAction(d)
        if d.argmax() == TurnAction::Wait && d.wait >= threshold && d.entropy() <= max_entropy)
}

#[async_trait]
impl WorkflowStrategy for WaitOnlyCascadeWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        self.stt.clone()
    }
    fn workflow_id(&self) -> &str {
        "W3-wait-only"
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        let r = Request {
            input,
            store,
            cancel,
        };
        r.cascade(self.stt.as_ref(), &self.tier1, &self.tier2, |p| {
            confident_wait(
                p.distribution,
                self.high_confidence_threshold,
                self.max_entropy,
            )
        })
        .await
    }
}
impl Request<'_> {
    async fn cascade(
        &self,
        stt: Option<&Stt>,
        tier1: &Model,
        tier2: &Model,
        accept: impl FnOnce(&PredictionRecord) -> bool,
    ) -> EvaluationOutput {
        let first = self
            .sequential(
                Evaluation::default(),
                stt,
                tier1,
                tier1.spec().required_evidence,
            )
            .await;
        let Some(p) = first.predictions.first() else {
            return first;
        };
        if accept(p) {
            return first;
        }
        let mut telemetry = p.clone();
        telemetry.is_shadow = true;
        let out = Evaluation {
            text: first.transcript,
            predictions: vec![telemetry],
            failures: first.failures,
        };
        self.sequential(out, stt, tier2, tier2.spec().required_evidence)
            .await
    }
}
#[async_trait]
impl WorkflowStrategy for MultimodalFusionWorkflow {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        match self {
            Self::Single { stt, .. } | Self::Dual { stt, .. } => Some(stt.clone()),
        }
    }
    fn workflow_id(&self) -> &str {
        "W4"
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput {
        let r = Request {
            input,
            store,
            cancel,
        };
        let mut out = Evaluation::default();
        match self {
            Self::Single { stt, decision } => {
                r.sequential(out, Some(stt), decision, Multimodal).await
            }
            Self::Dual { stt, ensemble } => {
                let [(audio, _), (text, _)] = ensemble.members.as_slice() else {
                    return out.finish(Err(invalid("dual fusion needs two members")));
                };
                let start = std::time::Instant::now();
                let (a, t) = tokio::join!(r.decide(audio, AudioOnly, None), async {
                    let transcript = r.transcribe(stt, cancel).await?;
                    let prediction = r.decide(text, TextOnly, Some(&transcript)).await;
                    Ok((transcript, prediction))
                });
                let (transcript, b) = match t {
                    Ok(pair) => pair,
                    Err(e) => return out.failed_stt(e),
                };
                out.text = Some(transcript);
                out.finish(a.and_then(|a| ensemble.fuse(input, vec![a, b?], start)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_has_distinct_id() {
        let w = HybridWorkflow {
            inner: Arc::new(FixedSilenceWorkflow { stt: None }),
        };
        assert_eq!(w.workflow_id(), "W5-hybrid");
    }

    #[test]
    fn only_turn_wait_can_stop_the_wait_only_cascade() {
        let turn = |r, w, i| {
            DecisionDistribution::TurnAction(TurnActionDistribution::new(r, w, i).unwrap())
        };
        let backchannel =
            DecisionDistribution::BargeInAction(BargeInDistribution::new(0., 1., 0.).unwrap());
        assert!(confident_wait(turn(0., 1., 0.), 1., 0.));
        assert!(!confident_wait(turn(1., 1., 0.), 0.5, 1.));
        assert!(!confident_wait(backchannel, 1., 0.));
    }
}
