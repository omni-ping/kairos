use crate::{RingBufferAudioStore, invalid};
use EvidenceRequirement::*;
use async_trait::async_trait;
use std::sync::Arc;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;

pub(crate) type Model = Arc<dyn TurnDecisionPort>;
pub(crate) fn probs(p: &PredictionRecord) -> [f64; 3] {
    match p.distribution {
        DecisionDistribution::TurnAction(d) => [d.respond, d.wait, d.ignore],
        DecisionDistribution::BargeInAction(d) => [d.interrupt, d.backchannel, d.noise],
    }
}
fn audio_veto(
    evidence: EvidenceRequirement,
    distribution: DecisionDistribution,
    threshold: f64,
) -> Option<TurnActionDistribution> {
    match (evidence, distribution) {
        (AudioOnly | Multimodal, DecisionDistribution::TurnAction(d)) if d.ignore >= threshold => {
            Some(d)
        }
        _ => None,
    }
}

pub struct EnsembleDecisionAdapter {
    pub(crate) members: Vec<(Model, f64)>,
    temperature: f64,
    audio_ignore_veto: Option<f64>,
    spec: DecisionModelSpec,
    trace: Arc<dyn TraceSink>,
}
impl EnsembleDecisionAdapter {
    pub fn new(
        members: Vec<(Model, f64)>,
        temperature: f64,
        trace: Arc<dyn TraceSink>,
    ) -> Result<Self, PortError> {
        let total = members.iter().map(|(_, w)| w).sum::<f64>();
        if !temperature.is_finite()
            || temperature <= 0.
            || !total.is_finite()
            || total <= 0.
            || members.iter().any(|(_, w)| *w <= 0.)
        {
            return Err(invalid("invalid ensemble weights or temperature"));
        }
        let mut spec = members[0].0.spec().clone();
        spec.model_id = "ensemble".into();
        spec.model_version = "1".into();
        for (m, _) in &members {
            if spec.required_evidence != m.spec().required_evidence {
                spec.required_evidence = Multimodal
            }
            spec.supported_schemas
                .retain(|s| m.spec().supported_schemas.contains(s));
        }
        if spec.supported_schemas.is_empty() {
            return Err(invalid("no common schema"));
        }
        Ok(Self {
            members,
            temperature,
            audio_ignore_veto: None,
            spec,
            trace,
        })
    }
    /// Preserve the strongest qualifying audio-only turn distribution instead of pooling it.
    pub fn with_audio_ignore_veto(mut self, threshold: f64) -> Result<Self, PortError> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(invalid("audio ignore threshold must be in [0, 1]"));
        }
        self.audio_ignore_veto = Some(threshold);
        Ok(self)
    }
    pub(crate) fn fuse(
        &self,
        i: &DecisionInput,
        records: Vec<PredictionRecord>,
        start: std::time::Instant,
    ) -> Result<PredictionRecord, PortError> {
        if records.len() != self.members.len() {
            return Err(invalid("missing ensemble member"));
        }
        let mut scores = [0.0; 3];
        let mut cond_scores = [0.0; 2];
        let mut ignore_scores = [0.0; 2];
        let mut ignore_weight = 0.0;
        let mut has_unmodeled = false;
        let total = self.members.iter().map(|(_, w)| w).sum::<f64>();
        let mut veto: Option<TurnActionDistribution> = None;
        for (mut p, (model, w)) in records.into_iter().zip(&self.members) {
            if p.schema != i.schema
                || p.snapshot_id != i.token.snapshot_id
                || !matches!(
                    (i.schema, p.distribution),
                    (
                        DecisionSchema::TurnAction,
                        DecisionDistribution::TurnAction(_)
                    ) | (
                        DecisionSchema::BargeInAction,
                        DecisionDistribution::BargeInAction(_)
                    )
                )
            {
                return Err(invalid("ensemble prediction mismatch"));
            }
            let ps = probs(&p);
            for (score, x) in scores.iter_mut().zip(ps) {
                if !(0.0..=1.).contains(&x) {
                    return Err(invalid("invalid probability"));
                }
                *score += w / total * x.max(f64::MIN_POSITIVE).ln();
            }
            if i.schema == DecisionSchema::TurnAction {
                let active = (ps[0] + ps[1]).max(f64::MIN_POSITIVE);
                cond_scores[0] += w / total * (ps[0] / active).max(f64::MIN_POSITIVE).ln();
                cond_scores[1] += w / total * (ps[1] / active).max(f64::MIN_POSITIVE).ln();
                if model.models_ignore() {
                    ignore_weight += w;
                    ignore_scores[0] += w * ps[2].max(f64::MIN_POSITIVE).ln();
                    ignore_scores[1] += w * (1. - ps[2]).max(f64::MIN_POSITIVE).ln();
                } else {
                    has_unmodeled = true;
                }
            }
            if let Some(threshold) = self.audio_ignore_veto
                && let Some(d) =
                    audio_veto(model.spec().required_evidence, p.distribution, threshold)
                && veto.is_none_or(|best| d.ignore > best.ignore)
            {
                veto = Some(d);
            }
            p.is_shadow = true;
            self.trace.record_prediction(i.stream_ms, &p);
        }
        let max = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let [a, b, c] = scores.map(|x| ((x - max) / self.temperature).exp());
        let distribution = match i.schema {
            DecisionSchema::TurnAction => DecisionDistribution::TurnAction(match veto {
                Some(audio) => audio,
                None if has_unmodeled && ignore_weight > 0. => {
                    let ig = ignore_scores.map(|x| x / ignore_weight);
                    let ig_max = ig[0].max(ig[1]);
                    let p_ig_num = ((ig[0] - ig_max) / self.temperature).exp();
                    let p_act_num = ((ig[1] - ig_max) / self.temperature).exp();
                    let p_ignore = p_ig_num / (p_ig_num + p_act_num);
                    let c_max = cond_scores[0].max(cond_scores[1]);
                    let r = ((cond_scores[0] - c_max) / self.temperature).exp();
                    let w = ((cond_scores[1] - c_max) / self.temperature).exp();
                    let active = 1. - p_ignore;
                    TurnActionDistribution::new(
                        active * r / (r + w),
                        active * w / (r + w),
                        p_ignore,
                    )
                    .map_err(|_| invalid("pool"))?
                }
                None => TurnActionDistribution::new(a, b, c).map_err(|_| invalid("pool"))?,
            }),
            DecisionSchema::BargeInAction => DecisionDistribution::BargeInAction(
                BargeInDistribution::new(a, b, c).map_err(|_| invalid("pool"))?,
            ),
        };
        Ok(PredictionRecord {
            model_id: self.spec.model_id.clone(),
            model_version: self.spec.model_version.clone(),
            question_version: self.spec.question_version.clone(),
            modality: match self.spec.required_evidence {
                TextOnly => EvidenceModality::TextOnly,
                AudioOnly => EvidenceModality::AudioOnly,
                Multimodal => EvidenceModality::Multimodal,
            },
            schema: i.schema,
            distribution,
            latency_ms: u64::try_from(start.elapsed().as_millis())
                .map_err(|_| invalid("ensemble latency overflow"))?,
            is_shadow: false,
            snapshot_id: i.token.snapshot_id,
        })
    }
}
#[async_trait]
impl TurnDecisionPort for EnsembleDecisionAdapter {
    fn models_ignore(&self) -> bool {
        self.members.iter().any(|(m, _)| m.models_ignore())
    }
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        s: &dyn AudioStore,
        c: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        validate_evidence(&self.spec, &i.evidence)?;
        let start = std::time::Instant::now();
        let child = c.child_token();
        let evaluations = self.members.iter().map(|(model, _)| async {
            let result = model.evaluate(i, s, &child).await;
            // Signal sibling work before try_join_all drops its pending futures.
            if result.is_err() {
                child.cancel();
            }
            result
        });
        let records = tokio::select! {
            biased;
            _=c.cancelled()=>return Err(PortError::Cancelled),
            records=futures::future::try_join_all(evaluations)=>records?,
        };
        self.fuse(i, records, start)
    }
}

pub struct ShadowDecisionAdapter {
    primary: Model,
    shadows: Vec<Model>,
    limit: Arc<Semaphore>,
    trace: Arc<dyn TraceSink>,
}
impl ShadowDecisionAdapter {
    pub fn new(
        primary: Model,
        shadows: Vec<Model>,
        limit: usize,
        trace: Arc<dyn TraceSink>,
    ) -> Result<Self, PortError> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&limit) {
            return Err(invalid("invalid shadow concurrency"));
        }
        Ok(Self {
            primary,
            shadows,
            limit: Arc::new(Semaphore::new(limit)),
            trace,
        })
    }
}
// Detached jobs cannot borrow the caller's store. Snapshot just the requested span.
fn snapshot(i: &DecisionInput, s: &dyn AudioStore) -> Result<RingBufferAudioStore, PortError> {
    let span = i
        .evidence
        .audio_span
        .as_ref()
        .ok_or_else(|| invalid("missing audio"))?;
    let samples = s.read_pcm_i16(span)?;
    let store = RingBufferAudioStore::new(samples.len());
    store.append(&AudioFrame {
        samples,
        start: span.start(),
        epoch: span.epoch,
        stream_id: span.stream_id.clone(),
        captured_wall_ms: None,
    })?;
    Ok(store)
}
#[async_trait]
impl TurnDecisionPort for ShadowDecisionAdapter {
    fn models_ignore(&self) -> bool {
        self.primary.models_ignore()
    }
    fn spec(&self) -> &DecisionModelSpec {
        self.primary.spec()
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        s: &dyn AudioStore,
        c: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        validate_evidence(self.spec(), &i.evidence)?;
        let mut audio = None;
        for m in &self.shadows {
            let store = if m.spec().required_evidence == TextOnly {
                RingBufferAudioStore::default()
            } else {
                match audio.get_or_insert_with(|| snapshot(i, s)) {
                    Ok(a) => a.clone(),
                    Err(e) => {
                        tracing::warn!(error = %e, "shadow snapshot failed");
                        continue;
                    }
                }
            };
            let (m, i, c, trace, limit) = (
                m.clone(),
                i.clone(),
                c.clone(),
                self.trace.clone(),
                self.limit.clone(),
            );
            tokio::spawn(async move {
                let _permit = tokio::select! {
                    biased;
                    _ = c.cancelled() => return,
                    p = limit.acquire() => p.expect("private semaphore"),
                };
                match m.evaluate(&i, &store, &c).await {
                    Ok(mut p) => {
                        p.is_shadow = true;
                        trace.record_prediction(i.stream_ms, &p)
                    }
                    Err(e) => {
                        tracing::warn!(model = %m.spec().model_id, error = %e, "shadow failed")
                    }
                }
            });
        }
        self.primary.evaluate(i, s, c).await
    }
}
pub struct WindowedBatchToStreamingAdapter {
    pub batch: Arc<dyn BatchSttPort>,
    pub interval_ms: u64,
}
struct Windows {
    batch: Arc<dyn BatchSttPort>,
    opts: SttOptions,
    store: RingBufferAudioStore,
    span: Option<AudioSpan>,
    interval: u64,
    next: u64,
    previous: String,
    revision: u64,
    session: CancellationToken,
    closed: bool,
}
#[async_trait]
impl StreamingSttPort for WindowedBatchToStreamingAdapter {
    fn model_id(&self) -> &str {
        self.batch.model_id()
    }
    fn is_native_streaming(&self) -> bool {
        false
    }
    async fn open_session(
        &self,
        opts: &SttOptions,
        c: &CancellationToken,
    ) -> Result<Box<dyn SttSession>, PortError> {
        if c.is_cancelled() {
            return Err(PortError::Cancelled);
        }
        let interval = self
            .interval_ms
            .checked_mul(16)
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("window interval"))?;
        Ok(Box::new(Windows {
            batch: self.batch.clone(),
            opts: opts.clone(),
            store: RingBufferAudioStore::new(usize::MAX),
            span: None,
            interval,
            next: interval,
            previous: String::new(),
            revision: 0,
            session: c.child_token(),
            closed: false,
        }))
    }
}
impl Windows {
    fn check(&self) -> Result<(), PortError> {
        if self.closed || self.session.is_cancelled() {
            Err(PortError::Cancelled)
        } else {
            Ok(())
        }
    }
    async fn decode(
        &mut self,
        span: AudioSpan,
        c: &CancellationToken,
        finalized: bool,
    ) -> Result<TranscriptRevision, PortError> {
        let job = self.session.child_token();
        let _guard = job.clone().drop_guard();
        let mut t = tokio::select! {biased;_=c.cancelled()=>return Err(PortError::Cancelled),_=job.cancelled()=>return Err(PortError::Cancelled),t=self.batch.transcribe(&span,&self.store,&self.opts,&job)=>t?};
        self.revision += 1;
        t.revision = self.revision;
        t.is_final = finalized;
        // Prefix length counts Unicode scalar values.
        t.stable_prefix_len = if finalized {
            t.text.chars().count()
        } else {
            self.previous
                .chars()
                .zip(t.text.chars())
                .take_while(|(a, b)| a == b)
                .count()
        };
        self.previous = t.text.clone();
        Ok(t)
    }
}
#[async_trait]
impl SttSession for Windows {
    async fn push_frame(&mut self, f: &AudioFrame) -> Result<(), PortError> {
        self.check()?;
        let s = self.store.append(f)?;
        let start = self.span.as_ref().map_or(s.start(), AudioSpan::start);
        self.span = Some(
            AudioSpan::new(f.stream_id.clone(), f.epoch, start, s.end())
                .map_err(|_| invalid("window"))?,
        );
        Ok(())
    }
    async fn next_revision(
        &mut self,
        c: &CancellationToken,
    ) -> Result<Option<TranscriptRevision>, PortError> {
        self.check()?;
        if c.is_cancelled() {
            return Err(PortError::Cancelled);
        }
        let Some(s) = &self.span else { return Ok(None) };
        if s.end().0 - s.start().0 < self.next {
            return Ok(None);
        }
        let span = AudioSpan::new(
            s.stream_id.clone(),
            s.epoch,
            s.start(),
            SampleIndex(s.start().0 + self.next),
        )
        .map_err(|_| invalid("window"))?;
        let t = self.decode(span, c, false).await?;
        self.next = self.next.saturating_add(self.interval);
        Ok(Some(t))
    }
    async fn finalize(&mut self, c: &CancellationToken) -> Result<TranscriptRevision, PortError> {
        self.check()?;
        let t = self
            .decode(
                self.span.clone().ok_or_else(|| invalid("empty session"))?,
                c,
                true,
            )
            .await?;
        self.closed = true;
        Ok(t)
    }
    async fn abort(&mut self) -> Result<(), PortError> {
        self.session.cancel();
        self.closed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_audio_or_multimodal_turn_ignore_can_veto() {
        let d = TurnActionDistribution::new(1., 0., 9.).unwrap();
        let turn = DecisionDistribution::TurnAction(d);
        let noise =
            DecisionDistribution::BargeInAction(BargeInDistribution::new(0., 0., 1.).unwrap());
        assert_eq!(audio_veto(AudioOnly, turn, 0.9), Some(d));
        assert_eq!(audio_veto(Multimodal, turn, 0.9), Some(d));
        assert_eq!(audio_veto(AudioOnly, noise, 0.9), None);
        assert_eq!(audio_veto(TextOnly, turn, 0.9), None);
    }

    struct NoopTrace;
    impl TraceSink for NoopTrace {
        fn record_event(&self, _: u64, _: u64, _: &DomainEvent) {}
        fn record_effect(&self, _: u64, _: u64, _: &Effect) {}
        fn record_prediction(&self, _: u64, _: &PredictionRecord) {}
    }
    fn spec(id: &str, qv: &str, req: EvidenceRequirement) -> DecisionModelSpec {
        DecisionModelSpec {
            model_id: id.into(),
            model_version: "1".into(),
            question_version: qv.into(),
            required_evidence: req,
            supported_schemas: vec![DecisionSchema::TurnAction],
        }
    }
    fn input() -> DecisionInput {
        DecisionInput {
            token: OperationToken {
                session_id: SessionId("s".into()),
                turn_id: TurnId(1),
                generation: Generation(1),
                snapshot_id: SnapshotId(1),
                operation_id: OperationId(1),
            },
            schema: DecisionSchema::TurnAction,
            stream_ms: 1000,
            timing: TurnTiming {
                ms_since_assistant: None,
                silence_ms: 200,
                speech_ms: 800,
                pause_count: 1,
                max_prior_pause_ms: 0,
                last_prior_pause_ms: 0,
            },
            assistant_state: AssistantState::Idle,
            history: vec![],
            evidence: TurnEvidence {
                audio_levels: None,
                transcript: None,
                audio_span: None,
                live_audio_span: None,
                max_audio_tail_ms: None,
            },
        }
    }
    fn rec(id: &str, r: f64, w: f64, ig: f64) -> PredictionRecord {
        PredictionRecord {
            model_id: id.into(),
            model_version: "1".into(),
            question_version: "v1".into(),
            modality: EvidenceModality::Multimodal,
            schema: DecisionSchema::TurnAction,
            distribution: DecisionDistribution::TurnAction(
                TurnActionDistribution::new(r, w, ig).unwrap(),
            ),
            latency_ms: 10,
            is_shadow: false,
            snapshot_id: SnapshotId(1),
        }
    }

    struct Timed {
        spec: DecisionModelSpec,
        seen: std::sync::OnceLock<CancellationToken>,
        fail: bool,
    }
    fn timed(fail: bool) -> Arc<Timed> {
        Arc::new(Timed {
            spec: spec("stub", "v1", AudioOnly),
            seen: Default::default(),
            fail,
        })
    }
    #[async_trait]
    impl TurnDecisionPort for Timed {
        fn spec(&self) -> &DecisionModelSpec {
            &self.spec
        }
        fn models_ignore(&self) -> bool {
            false
        }
        async fn evaluate(
            &self,
            _: &DecisionInput,
            _: &dyn AudioStore,
            c: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            self.seen.set(c.clone()).unwrap();
            if self.fail {
                return Err(PortError::Unavailable);
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            Ok(rec("stub", 0.5, 0.5, 0.))
        }
    }
    fn audio_input(store: &RingBufferAudioStore) -> DecisionInput {
        let mut i = input();
        i.evidence.audio_span = Some(
            store
                .append(&AudioFrame {
                    stream_id: StreamId("a".into()),
                    epoch: StreamEpoch(0),
                    start: SampleIndex(0),
                    samples: vec![1; 160],
                    captured_wall_ms: None,
                })
                .unwrap(),
        );
        i
    }
    #[test]
    fn rejects_nonpositive_members() {
        for w in [0., -0.5] {
            assert!(
                EnsembleDecisionAdapter::new(
                    vec![(timed(false), 1.), (timed(false), w)],
                    1.,
                    Arc::new(NoopTrace)
                )
                .is_err()
            );
        }
    }
    #[tokio::test]
    async fn concurrent_latency_and_binary_capability() {
        let members = (0..3).map(|_| (timed(false) as Model, 1.)).collect();
        let ens = EnsembleDecisionAdapter::new(members, 1., Arc::new(NoopTrace)).unwrap();
        assert!(!ens.models_ignore());
        let store = RingBufferAudioStore::default();
        let i = audio_input(&store);
        let start = std::time::Instant::now();
        let p = ens
            .evaluate(&i, &store, &CancellationToken::new())
            .await
            .unwrap();
        let elapsed = start.elapsed().as_millis();
        assert!(elapsed < 120, "{elapsed} ms");
        assert!((50..=elapsed).contains(&u128::from(p.latency_ms)));
        let shadow =
            ShadowDecisionAdapter::new(Arc::new(ens), vec![], 1, Arc::new(NoopTrace)).unwrap();
        assert!(!shadow.models_ignore());
    }
    #[tokio::test]
    async fn failure_cancels_only_siblings() {
        let slow = timed(false);
        let ens = EnsembleDecisionAdapter::new(
            vec![(slow.clone(), 1.), (timed(true), 1.)],
            1.,
            Arc::new(NoopTrace),
        )
        .unwrap();
        let store = RingBufferAudioStore::default();
        let parent = CancellationToken::new();
        assert_eq!(
            ens.evaluate(&audio_input(&store), &store, &parent)
                .await
                .unwrap_err(),
            PortError::Unavailable
        );
        assert!(slow.seen.get().unwrap().is_cancelled());
        assert!(!parent.is_cancelled());
    }
    #[tokio::test]
    async fn parent_cancellation_stops_inflight_evaluation() {
        let slow = timed(false);
        let ens = EnsembleDecisionAdapter::new(vec![(slow.clone(), 1.)], 1., Arc::new(NoopTrace))
            .unwrap();
        let store = RingBufferAudioStore::default();
        let parent = CancellationToken::new();
        let i = audio_input(&store);
        let (result, ()) =
            tokio::join!(biased;ens.evaluate(&i,&store,&parent),async {parent.cancel()});
        assert_eq!(result.unwrap_err(), PortError::Cancelled);
        assert!(slow.seen.get().unwrap().is_cancelled());
    }
    #[test]
    fn factored_pool_preserves_ignore_mass_with_binary_experts() {
        struct Stub(DecisionModelSpec);
        #[async_trait]
        impl TurnDecisionPort for Stub {
            fn spec(&self) -> &DecisionModelSpec {
                &self.0
            }
            async fn evaluate(
                &self,
                _: &DecisionInput,
                _: &dyn AudioStore,
                _: &CancellationToken,
            ) -> Result<PredictionRecord, PortError> {
                unreachable!()
            }
        }
        let ens = EnsembleDecisionAdapter::new(
            vec![
                (
                    Arc::new(Stub(spec("lk", "v1-binary-ignore-unmodeled", TextOnly))),
                    1.0,
                ),
                (
                    Arc::new(Stub(spec(
                        "st",
                        "binary-complete-incomplete-ignore-unmodeled",
                        AudioOnly,
                    ))),
                    1.0,
                ),
                (Arc::new(Stub(spec("gm", "v1", Multimodal))), 1.0),
            ],
            1.0,
            Arc::new(NoopTrace),
        )
        .unwrap()
        .with_audio_ignore_veto(0.60)
        .unwrap();
        assert!(ens.models_ignore());
        let input = input();
        // Below veto threshold (0.45): binary experts must NOT crush ignore to ~0.
        let fused = ens
            .fuse(
                &input,
                vec![
                    rec("lk", 0.5, 0.5, 0.0),
                    rec("st", 0.5, 0.5, 0.0),
                    rec("gm", 0.3, 0.25, 0.45),
                ],
                std::time::Instant::now(),
            )
            .unwrap();
        let DecisionDistribution::TurnAction(d) = fused.distribution else {
            panic!()
        };
        assert!((d.ignore - 0.45).abs() < 1e-6, "got {}", d.ignore);
        // Above veto threshold (0.85): multimodal ignore triggers veto cleanly.
        let vetoed = ens
            .fuse(
                &input,
                vec![
                    rec("lk", 0.9, 0.1, 0.0),
                    rec("st", 0.9, 0.1, 0.0),
                    rec("gm", 0.1, 0.05, 0.85),
                ],
                std::time::Instant::now(),
            )
            .unwrap();
        let DecisionDistribution::TurnAction(dv) = vetoed.distribution else {
            panic!()
        };
        assert!((dv.ignore - 0.85).abs() < 1e-6, "got {}", dv.ignore);
    }
}
