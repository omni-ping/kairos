use super::*;
use serde::Deserialize;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Coefficients follow member order. Absent diagnostics contribute zero.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CombinerConfig {
    pub member_weights: Vec<f64>,
    pub bias: f64,
    pub w_log_silence_ms: f64,
    pub w_log_speech_ms: f64,
    pub w_pause_count: f64,
    pub w_no_speech_prob: f64,
    pub w_avg_logprob: f64,
    pub audio_ignore_veto: Option<f64>,
    /// Applied to `ln(1 + timing.max_prior_pause_ms)`; `0` disables the feature.
    #[serde(default)]
    pub w_log_max_prior_pause_ms: f64,
    /// Reuse member distributions across silence rungs of one unchanged pause.
    #[serde(default)]
    pub cache_members_per_pause: bool,
    #[serde(default)]
    pub clamp_member_probs: Option<f64>,
    #[serde(default)]
    pub ignore_member_weights: Option<Vec<f64>>,
    #[serde(default)]
    pub ignore_bias: f64,
    #[serde(default)]
    pub attenuate_eot_by_active: bool,
    #[serde(default)]
    pub w_ignore_rms_dbfs: f64,
    #[serde(default)]
    pub w_ignore_snr_db: f64,
    #[serde(default = "rms_center")]
    pub rms_dbfs_center: f64,
    #[serde(default = "snr_center")]
    pub snr_db_center: f64,
    /// Log-odds offset added to IGNORE when the immediately preceding turn was the assistant.
    #[serde(default)]
    pub w_ignore_has_assistant_prompt: f64,
    /// Optional sigmoid gate on silence accumulation: scales `w_log_silence_ms` by `sigmoid((z_models - tau) / scale)`.
    #[serde(default)]
    pub silence_gate_threshold: Option<f64>,
    /// Scale (> 0) for `silence_gate_threshold`; defaults to `1.0`.
    #[serde(default = "silence_gate_scale")]
    pub silence_gate_scale: f64,
    /// When `cache_members_per_pause` is enabled, re-evaluate `AudioOnly` members using
    /// `TurnEvidence::live_audio_span` on rungs with `silence_ms >= min_ms` whenever the live
    /// audio span advances, while keeping `TextOnly` members cached across the pause.
    #[serde(default)]
    pub live_audio_rescore_min_ms: Option<u64>,
}
fn invalid(msg: &str) -> PortError {
    PortError::InvalidInput(msg.into())
}
fn rms_center() -> f64 {
    -25.
}
fn snr_center() -> f64 {
    15.
}
fn silence_gate_scale() -> f64 {
    1.
}
fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z).exp())
}
impl CombinerConfig {
    fn odds(&self, a: f64, b: f64) -> f64 {
        let eps = self.clamp_member_probs.unwrap_or(f64::MIN_POSITIVE);
        a.clamp(eps, 1. - eps).ln() - b.clamp(eps, 1. - eps).ln()
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PortError> {
        let config: Self =
            serde_json::from_slice(&std::fs::read(path).map_err(backend)?).map_err(backend)?;
        config.validate(config.member_weights.len())?;
        Ok(config)
    }
    pub fn validate(&self, count: usize) -> Result<(), PortError> {
        if count == 0 || self.member_weights.len() != count {
            return Err(invalid(
                "expected one weight per member and at least one member",
            ));
        }
        if self
            .clamp_member_probs
            .is_some_and(|v| !(v > 0. && v <= 0.1))
        {
            return Err(invalid("invalid member probability clamp"));
        }
        if self
            .ignore_member_weights
            .as_ref()
            .is_some_and(|w| w.len() != count || w.iter().any(|v| !v.is_finite() || *v < 0.))
        {
            return Err(invalid("invalid ignore member weights"));
        }
        if self
            .member_weights
            .iter()
            .copied()
            .chain([
                self.bias,
                self.ignore_bias,
                self.w_ignore_rms_dbfs,
                self.w_ignore_snr_db,
                self.rms_dbfs_center,
                self.snr_db_center,
                self.w_log_silence_ms,
                self.w_log_speech_ms,
                self.w_pause_count,
                self.w_no_speech_prob,
                self.w_avg_logprob,
                self.w_log_max_prior_pause_ms,
                self.w_ignore_has_assistant_prompt,
                self.silence_gate_scale,
            ])
            .any(|v| !v.is_finite())
            || self.silence_gate_scale <= 0.
            || self.silence_gate_threshold.is_some_and(|v| !v.is_finite())
            || self
                .audio_ignore_veto
                .is_some_and(|v| !(0.0..=1.).contains(&v))
        {
            return Err(invalid("invalid coefficient or audio veto threshold"));
        }
        Ok(())
    }
    fn fuse(
        &self,
        i: &DecisionInput,
        members: &[(TurnActionDistribution, bool, EvidenceRequirement)],
    ) -> Result<TurnActionDistribution, PortError> {
        let diag = i.evidence.transcript.as_ref().map(|t| &t.diagnostics);
        let log_ms = |ms| (Duration::from_millis(ms).as_secs_f64() * 1000.).ln_1p();
        let mut z_models = 0.;
        let mut veto: Option<TurnActionDistribution> = None;
        let mut ignore_sum = 0.;
        let mut weight_sum = 0.;
        for (idx, ((d, models_ignore, kind), w)) in
            members.iter().zip(&self.member_weights).enumerate()
        {
            if [d.respond, d.wait, d.ignore]
                .iter()
                .any(|v| !(0.0..=1.).contains(v))
                || (d.respond + d.wait + d.ignore - 1.).abs() > 1e-6
            {
                return Err(invalid("invalid member probabilities"));
            }
            let scale = if *models_ignore && self.attenuate_eot_by_active {
                1. - d.ignore
            } else {
                1.
            };
            z_models += w * scale * self.odds(d.respond, d.wait);
            if *models_ignore {
                let weight = self
                    .ignore_member_weights
                    .as_ref()
                    .map_or(1., |weights| weights[idx]);
                ignore_sum += weight * self.odds(d.ignore, 1. - d.ignore);
                weight_sum += weight;
                if *kind != EvidenceRequirement::TextOnly
                    && self.audio_ignore_veto.is_some_and(|t| d.ignore >= t)
                    && veto.is_none_or(|v| v.ignore < d.ignore)
                {
                    veto = Some(*d)
                }
            }
        }
        if let Some(d) = veto {
            return Ok(d);
        }
        // Center log_ms at 300ms when silence_gate_threshold is active so the gate
        // modulates only extra silence growth past 300ms without collapsing baseline odds.
        const BASE_LOG_MS: f64 = 5.707110264748875; // 300.0_f64.ln_1p()
        let silence_term = match self.silence_gate_threshold {
            None => self.w_log_silence_ms * log_ms(i.timing.silence_ms),
            Some(tau) => {
                let gate = sigmoid((z_models - tau) / self.silence_gate_scale);
                self.w_log_silence_ms
                    * (BASE_LOG_MS + gate * (log_ms(i.timing.silence_ms) - BASE_LOG_MS))
            }
        };
        let z = self.bias
            + z_models
            + silence_term
            + self.w_log_speech_ms * log_ms(i.timing.speech_ms)
            + self.w_pause_count * f64::from(i.timing.pause_count)
            + self.w_log_max_prior_pause_ms * log_ms(i.timing.max_prior_pause_ms)
            + self.w_no_speech_prob
                * f64::from(diag.and_then(|d| d.no_speech_prob).unwrap_or_default())
            + self.w_avg_logprob * f64::from(diag.and_then(|d| d.avg_logprob).unwrap_or_default());
        if !z.is_finite() {
            return Err(invalid("non-finite combiner score"));
        }
        let ignore = if weight_sum > 0. {
            let acoustic = i.evidence.audio_levels.map_or(0., |a| {
                self.w_ignore_rms_dbfs * (f64::from(a.rms_dbfs) - self.rms_dbfs_center)
                    + self.w_ignore_snr_db * (f64::from(a.snr_db) - self.snr_db_center)
            });
            let prompt_prior = if i
                .history
                .last()
                .is_some_and(|t| t.role == ConversationRole::Assistant)
            {
                self.w_ignore_has_assistant_prompt
            } else {
                0.
            };
            let score = ignore_sum / weight_sum + self.ignore_bias + acoustic + prompt_prior;
            if !score.is_finite() {
                return Err(invalid("non-finite ignore score"));
            }
            sigmoid(score)
        } else {
            0.
        };
        let p = sigmoid(z);
        TurnActionDistribution::new((1. - ignore) * p, (1. - ignore) * (1. - p), ignore)
            .map_err(backend)
    }
}

type Member = (TurnActionDistribution, bool, EvidenceRequirement);

/// Identifies one uninterrupted pause: only `timing.silence_ms` may differ between rungs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PauseKey {
    session_id: SessionId,
    turn_id: TurnId,
    generation: Generation,
    audio_span: Option<AudioSpan>,
    transcript_text: Option<String>,
    history: Vec<(ConversationRole, String)>,
}
impl PauseKey {
    fn of(i: &DecisionInput) -> Self {
        Self {
            session_id: i.token.session_id.clone(),
            turn_id: i.token.turn_id,
            generation: i.token.generation,
            audio_span: i.evidence.audio_span.clone(),
            history: i.history.iter().map(|t| (t.role, t.text.clone())).collect(),
            transcript_text: i.evidence.transcript.as_ref().map(|t| t.text.clone()),
        }
    }
}
struct CachedPause {
    key: PauseKey,
    last_audio_span: Option<AudioSpan>,
    members: Vec<Member>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct AudioPrefetchKey {
    session_id: SessionId,
    turn_id: TurnId,
    generation: Generation,
    audio_span: Option<AudioSpan>,
}
impl AudioPrefetchKey {
    fn of(i: &DecisionInput, audio_span: Option<AudioSpan>) -> Self {
        Self {
            session_id: i.token.session_id.clone(),
            turn_id: i.token.turn_id,
            generation: i.token.generation,
            audio_span,
        }
    }
}
struct CachedAudioPrefetch {
    key: AudioPrefetchKey,
    members: Vec<(usize, Member)>,
}

pub struct MetaCombinerDecisionAdapter {
    members: Vec<Arc<dyn TurnDecisionPort>>,
    config: CombinerConfig,
    spec: DecisionModelSpec,
    /// Bounded to the single most recent pause.
    cache: Mutex<Option<CachedPause>>,
    /// Bounded to the single in-flight pause audio prefetch.
    audio_prefetch: Mutex<Option<CachedAudioPrefetch>>,
}
impl MetaCombinerDecisionAdapter {
    pub fn new(
        members: Vec<Arc<dyn TurnDecisionPort>>,
        config: CombinerConfig,
    ) -> Result<Self, PortError> {
        config.validate(members.len())?;
        if let Some(weights) = &config.ignore_member_weights
            && members.iter().any(|m| m.models_ignore())
            && !members
                .iter()
                .zip(weights)
                .any(|(m, w)| m.models_ignore() && *w > 0.)
        {
            return Err(invalid("ignore-capable members need positive total weight"));
        }
        let mut required_evidence = members[0].spec().required_evidence;
        for m in &members {
            if !m
                .spec()
                .supported_schemas
                .contains(&DecisionSchema::TurnAction)
            {
                return Err(invalid("member lacks TurnAction support"));
            }
            if required_evidence != m.spec().required_evidence {
                required_evidence = EvidenceRequirement::Multimodal
            }
        }
        Ok(Self {
            members,
            config,
            cache: Mutex::new(None),
            audio_prefetch: Mutex::new(None),
            spec: DecisionModelSpec {
                model_id: "meta-combiner".into(),
                model_version: "1".into(),
                question_version: "v1".into(),
                required_evidence,
                supported_schemas: vec![DecisionSchema::TurnAction],
            },
        })
    }

    fn effective_audio_span(&self, i: &DecisionInput) -> Option<AudioSpan> {
        if self
            .config
            .live_audio_rescore_min_ms
            .is_some_and(|min_ms| i.timing.silence_ms >= min_ms)
            && i.evidence.live_audio_span.is_some()
        {
            i.evidence.live_audio_span.clone()
        } else {
            i.evidence.audio_span.clone()
        }
    }

    fn audio_input(&self, i: &DecisionInput, audio_span: &Option<AudioSpan>) -> DecisionInput {
        let mut cloned = i.clone();
        if audio_span.is_some() {
            cloned.evidence.audio_span = audio_span.clone();
        }
        cloned
    }
}
#[async_trait]
impl TurnDecisionPort for MetaCombinerDecisionAdapter {
    fn models_ignore(&self) -> bool {
        self.members.iter().any(|m| m.models_ignore())
    }
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        check(cancel)?;
        validate_evidence(self.spec(), &i.evidence)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(invalid("expected turn action"));
        }
        let audio_span = self.effective_audio_span(i);
        let key = self.config.cache_members_per_pause.then(|| PauseKey::of(i));
        let mut slots: Vec<Option<Member>> = vec![None; self.members.len()];
        if let Some(key) = &key {
            let cached = self
                .cache
                .lock()
                .map_err(backend)?
                .as_ref()
                .filter(|c| &c.key == key)
                .map(|c| (c.last_audio_span.clone(), c.members.clone()));
            if let Some((last_audio_span, members)) = cached {
                let rescore_audio = self
                    .config
                    .live_audio_rescore_min_ms
                    .is_some_and(|min_ms| i.timing.silence_ms >= min_ms)
                    && audio_span != last_audio_span
                    && self
                        .members
                        .iter()
                        .any(|m| m.spec().required_evidence == EvidenceRequirement::AudioOnly);
                if !rescore_audio {
                    let d = self.config.fuse(i, &members)?;
                    return Ok(decision::prediction(
                        self.spec(),
                        i,
                        DecisionDistribution::TurnAction(d),
                        0,
                    ));
                }
                for (idx, member) in members.into_iter().enumerate() {
                    if self.members[idx].spec().required_evidence != EvidenceRequirement::AudioOnly
                    {
                        slots[idx] = Some(member);
                    }
                }
            }
        }
        let start = Instant::now();
        let prefetch_key = AudioPrefetchKey::of(i, audio_span.clone());
        let prefetched = self
            .audio_prefetch
            .lock()
            .map_err(backend)?
            .take()
            .filter(|p| p.key == prefetch_key)
            .map(|p| p.members)
            .unwrap_or_default();
        for (idx, member) in prefetched {
            if idx < slots.len() && slots[idx].is_none() {
                slots[idx] = Some(member);
            }
        }
        let audio_i = self.audio_input(i, &audio_span);
        let child = cancel.child_token();
        let jobs = self
            .members
            .iter()
            .enumerate()
            .filter(|(idx, _)| slots[*idx].is_none())
            .map(|(idx, m)| {
                let child = child.clone();
                let req = if m.spec().required_evidence == EvidenceRequirement::AudioOnly {
                    &audio_i
                } else {
                    i
                };
                async move {
                    let r = m
                        .evaluate(req, store, &child)
                        .await
                        .inspect_err(|_| child.cancel())?;
                    let DecisionDistribution::TurnAction(d) = r.distribution else {
                        child.cancel();
                        return Err(invalid("expected turn distribution"));
                    };
                    Ok((idx, (d, m.models_ignore(), m.spec().required_evidence)))
                }
            });
        let computed = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            r = futures::future::try_join_all(jobs) => r?,
        };
        for (idx, member) in computed {
            slots[idx] = Some(member);
        }
        let results: Vec<Member> = slots
            .into_iter()
            .map(|m| m.ok_or_else(|| invalid("missing member prediction")))
            .collect::<Result<_, _>>()?;
        let d = self.config.fuse(i, &results)?;
        if let Some(key) = key {
            *self.cache.lock().map_err(backend)? = Some(CachedPause {
                key,
                last_audio_span: audio_span,
                members: results,
            });
        }
        Ok(decision::prediction(
            self.spec(),
            i,
            DecisionDistribution::TurnAction(d),
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
    async fn prefetch_audio(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<(), PortError> {
        check(cancel)?;
        let audio_span = self.effective_audio_span(i);
        if i.schema != DecisionSchema::TurnAction || audio_span.is_none() {
            return Ok(());
        }
        let prefetch_key = AudioPrefetchKey::of(i, audio_span.clone());
        // Skip if pause cache or prefetch already holds this exact audio span.
        if self.config.cache_members_per_pause
            && self
                .cache
                .lock()
                .map_err(backend)?
                .as_ref()
                .is_some_and(|c| {
                    c.key.session_id == prefetch_key.session_id
                        && c.key.turn_id == prefetch_key.turn_id
                        && c.key.generation == prefetch_key.generation
                        && c.last_audio_span == prefetch_key.audio_span
                })
        {
            return Ok(());
        }
        if self
            .audio_prefetch
            .lock()
            .map_err(backend)?
            .as_ref()
            .is_some_and(|p| p.key == prefetch_key)
        {
            return Ok(());
        }
        let audio_indices: Vec<usize> = self
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.spec().required_evidence == EvidenceRequirement::AudioOnly)
            .map(|(idx, _)| idx)
            .collect();
        if audio_indices.is_empty() {
            return Ok(());
        }
        let audio_i = self.audio_input(i, &audio_span);
        let child = cancel.child_token();
        let jobs = audio_indices.into_iter().map(|idx| {
            let m = self.members[idx].clone();
            let child = child.clone();
            let req = &audio_i;
            async move {
                let r = m
                    .evaluate(req, store, &child)
                    .await
                    .inspect_err(|_| child.cancel())?;
                let DecisionDistribution::TurnAction(d) = r.distribution else {
                    child.cancel();
                    return Err(invalid("expected turn distribution"));
                };
                Ok((idx, (d, m.models_ignore(), m.spec().required_evidence)))
            }
        });
        let computed = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            r = futures::future::try_join_all(jobs) => r?,
        };
        *self.audio_prefetch.lock().map_err(backend)? = Some(CachedAudioPrefetch {
            key: prefetch_key,
            members: computed,
        });
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timing_and_ignore() {
        let mut i = crate::tests::input();
        i.evidence
            .transcript
            .as_mut()
            .unwrap()
            .diagnostics
            .avg_logprob = Some(-0.5);
        let mut c = config();
        let text = TurnActionDistribution::new(0.75, 0.25, 0.).unwrap();
        let audio = TurnActionDistribution::new(0.1, 0.1, 0.8).unwrap();
        let members = [
            (text, false, EvidenceRequirement::TextOnly),
            (audio, true, EvidenceRequirement::AudioOnly),
        ];
        let d = c.fuse(&i, &members).unwrap();
        let expected = 3.0 + 2. * 3f64.ln() + 501f64.ln() - 41f64.ln();
        assert!(((d.respond / d.wait).ln() - expected).abs() < 1e-6);
        assert!((d.ignore - 0.8).abs() < 1e-9);
        c.audio_ignore_veto = Some(0.7);
        assert_eq!(c.fuse(&i, &members).unwrap(), audio);
        c.audio_ignore_veto = Some(1.1);
        assert!(c.validate(2).is_err());
    }

    #[test]
    fn max_prior_pause_weight_is_opt_in_and_validated() {
        let mut i = crate::tests::input();
        i.timing.max_prior_pause_ms = 700;
        let mut c = config();
        assert_eq!(c.w_log_max_prior_pause_ms, 0.);
        assert!(!c.cache_members_per_pause);
        let members = [(
            TurnActionDistribution::new(0.5, 0.5, 0.).unwrap(),
            false,
            EvidenceRequirement::TextOnly,
        )];
        c.member_weights = vec![1.];
        let base = c.fuse(&i, &members).unwrap();
        c.w_log_max_prior_pause_ms = -0.5;
        let d = c.fuse(&i, &members).unwrap();
        let shift = (d.respond / d.wait).ln() - (base.respond / base.wait).ln();
        assert!((shift + 0.5 * 701f64.ln()).abs() < 1e-9);
        for bad in [f64::NAN, f64::INFINITY] {
            c.w_log_max_prior_pause_ms = bad;
            assert!(c.validate(1).is_err());
        }
    }

    struct Counting(FixedSilenceDecision, std::sync::atomic::AtomicUsize, bool);
    #[async_trait]
    impl TurnDecisionPort for Counting {
        fn models_ignore(&self) -> bool {
            self.2
        }
        fn spec(&self) -> &DecisionModelSpec {
            self.0.spec()
        }
        async fn evaluate(
            &self,
            i: &DecisionInput,
            _: &dyn AudioStore,
            _: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let d = TurnActionDistribution::new(0.6, 0.3, 0.1).unwrap();
            let mut r =
                decision::prediction(self.spec(), i, DecisionDistribution::TurnAction(d), 0);
            r.latency_ms = 250;
            Ok(r)
        }
    }
    fn counting(models_ignore: bool) -> Arc<Counting> {
        Arc::new(Counting(
            FixedSilenceDecision::new(1),
            Default::default(),
            models_ignore,
        ))
    }
    fn calls(m: &Counting) -> usize {
        m.1.load(std::sync::atomic::Ordering::SeqCst)
    }

    #[tokio::test]
    async fn pause_cache_reuses_members_across_rungs_until_generation_changes() {
        let (a, b) = (counting(false), counting(true));
        let mut c = config();
        c.cache_members_per_pause = true;
        let adapter = MetaCombinerDecisionAdapter::new(vec![a.clone(), b.clone()], c).unwrap();
        let store = crate::tests::Store(0);
        let token = CancellationToken::new();
        let mut i = crate::tests::input();
        let mut seen = vec![];
        for (rung, (silence_ms, snapshot)) in
            [(200, 10), (500, 11), (900, 12)].into_iter().enumerate()
        {
            i.timing.silence_ms = silence_ms;
            i.token.snapshot_id = SnapshotId(snapshot);
            let r = adapter.evaluate(&i, &store, &token).await.unwrap();
            assert_eq!(r.snapshot_id, i.token.snapshot_id);
            if rung > 0 {
                assert_eq!(
                    r.latency_ms, 0,
                    "cached rung {rung} must not wait on members"
                );
            }
            let DecisionDistribution::TurnAction(d) = r.distribution else {
                panic!()
            };
            seen.push(d);
        }
        assert_eq!((calls(&a), calls(&b)), (1, 1));
        // Re-fusion uses the current silence: w_log_silence_ms = 1 raises respond odds.
        assert!(seen[0].respond < seen[1].respond && seen[1].respond < seen[2].respond);

        i.token.generation = Generation(1);
        adapter.evaluate(&i, &store, &token).await.unwrap();
        assert_eq!((calls(&a), calls(&b)), (2, 2));
        // Only the latest pause is retained: the previous generation misses now.
        i.token.generation = Generation(0);
        adapter.evaluate(&i, &store, &token).await.unwrap();
        assert_eq!((calls(&a), calls(&b)), (3, 3));
        // A changed transcript within the same generation also refreshes members.
        i.evidence.transcript.as_mut().unwrap().text = "hello there".into();
        adapter.evaluate(&i, &store, &token).await.unwrap();
        assert_eq!((calls(&a), calls(&b)), (4, 4));
        i.history.push(ConversationTurn {
            role: ConversationRole::Assistant,
            text: "hello".into(),
            stream_ms: 0,
            was_truncated: false,
        });
        adapter.evaluate(&i, &store, &token).await.unwrap();
        i.history.last_mut().unwrap().text.push('?');
        adapter.evaluate(&i, &store, &token).await.unwrap();
        assert_eq!((calls(&a), calls(&b)), (6, 6));
        // Cached hits still honour cancellation.
        token.cancel();
        assert!(matches!(
            adapter.evaluate(&i, &store, &token).await,
            Err(PortError::Cancelled)
        ));
    }

    #[tokio::test]
    async fn pause_cache_is_disabled_by_default() {
        let (a, b) = (counting(false), counting(true));
        let adapter =
            MetaCombinerDecisionAdapter::new(vec![a.clone(), b.clone()], config()).unwrap();
        let mut i = crate::tests::input();
        for silence_ms in [200, 500, 900] {
            i.timing.silence_ms = silence_ms;
            adapter
                .evaluate(&i, &crate::tests::Store(0), &CancellationToken::new())
                .await
                .unwrap();
        }
        assert_eq!((calls(&a), calls(&b)), (3, 3));
    }

    #[tokio::test]
    async fn live_audio_rescores_audio_only_while_keeping_text_cached() {
        struct TypedCounting {
            spec: DecisionModelSpec,
            calls: std::sync::atomic::AtomicUsize,
            seen_ends: Mutex<Vec<u64>>,
        }
        #[async_trait]
        impl TurnDecisionPort for TypedCounting {
            fn models_ignore(&self) -> bool {
                false
            }
            fn spec(&self) -> &DecisionModelSpec {
                &self.spec
            }
            async fn evaluate(
                &self,
                i: &DecisionInput,
                _: &dyn AudioStore,
                _: &CancellationToken,
            ) -> Result<PredictionRecord, PortError> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if let Some(span) = &i.evidence.audio_span {
                    self.seen_ends.lock().unwrap().push(span.end().0);
                }
                let d = TurnActionDistribution::new(0.6, 0.4, 0.0).unwrap();
                Ok(decision::prediction(
                    &self.spec,
                    i,
                    DecisionDistribution::TurnAction(d),
                    1,
                ))
            }
        }
        let make = |id: &str, req: EvidenceRequirement| {
            Arc::new(TypedCounting {
                spec: DecisionModelSpec {
                    model_id: id.into(),
                    model_version: "1".into(),
                    question_version: "v1".into(),
                    required_evidence: req,
                    supported_schemas: vec![DecisionSchema::TurnAction],
                },
                calls: Default::default(),
                seen_ends: Mutex::new(vec![]),
            })
        };
        let text = make("text", EvidenceRequirement::TextOnly);
        let audio = make("audio", EvidenceRequirement::AudioOnly);
        let mut cfg = config();
        cfg.cache_members_per_pause = true;
        cfg.live_audio_rescore_min_ms = Some(500);
        let adapter =
            MetaCombinerDecisionAdapter::new(vec![text.clone(), audio.clone()], cfg).unwrap();
        let mut i = crate::tests::input();
        let base_span = i.evidence.audio_span.clone().unwrap();
        // Rung 0 (< 500ms): runs both text and audio once using base_span.
        i.timing.silence_ms = 300;
        i.evidence.live_audio_span = Some(base_span.clone());
        adapter
            .evaluate(&i, &crate::tests::Store(0), &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            (
                text.calls.load(std::sync::atomic::Ordering::SeqCst),
                audio.calls.load(std::sync::atomic::Ordering::SeqCst)
            ),
            (1, 1)
        );
        // Rung 1 (>= 500ms) with extended live_audio_span: keeps text cached, re-runs audio.
        let ext_end = base_span.end().0 + 4800;
        i.timing.silence_ms = 600;
        i.evidence.live_audio_span = Some(
            AudioSpan::new(
                base_span.stream_id.clone(),
                base_span.epoch,
                base_span.start(),
                SampleIndex(ext_end),
            )
            .unwrap(),
        );
        adapter
            .evaluate(&i, &crate::tests::Store(0), &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            (
                text.calls.load(std::sync::atomic::Ordering::SeqCst),
                audio.calls.load(std::sync::atomic::Ordering::SeqCst)
            ),
            (1, 2)
        );
        assert_eq!(*audio.seen_ends.lock().unwrap(), vec![base_span.end().0, ext_end]);
        // Same live_audio_span on repeat: stays cached for both.
        adapter
            .evaluate(&i, &crate::tests::Store(0), &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            (
                text.calls.load(std::sync::atomic::Ordering::SeqCst),
                audio.calls.load(std::sync::atomic::Ordering::SeqCst)
            ),
            (1, 2)
        );
    }

    fn config() -> CombinerConfig {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("combiner.json");
        std::fs::write(
            &file,
            r#"{
    "member_weights":[2,0], "bias":1,
    "w_log_silence_ms":1, "w_log_speech_ms":-1,
    "w_pause_count":2, "w_no_speech_prob":5, "w_avg_logprob":2
}"#,
        )
        .unwrap();
        CombinerConfig::load(file).unwrap()
    }
    struct Binary(FixedSilenceDecision, tokio::sync::Barrier);
    #[async_trait]
    impl TurnDecisionPort for Binary {
        fn models_ignore(&self) -> bool {
            false
        }
        fn spec(&self) -> &DecisionModelSpec {
            self.0.spec()
        }
        async fn evaluate(
            &self,
            i: &DecisionInput,
            s: &dyn AudioStore,
            c: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            self.1.wait().await;
            self.0.evaluate(i, s, c).await
        }
    }
    #[tokio::test]
    async fn members_overlap_and_calibration_preserves_capability() {
        let model = Arc::new(CalibratedDecisionAdapter::new(
            Binary(FixedSilenceDecision::new(1), tokio::sync::Barrier::new(2)),
            CalibrationProfile::default(),
        ));
        assert!(!model.models_ignore());
        assert!(MetaCombinerDecisionAdapter::new(vec![model.clone()], config()).is_err());
        let adapter =
            MetaCombinerDecisionAdapter::new(vec![model.clone(), model], config()).unwrap();
        assert!(!adapter.models_ignore());
        let token = CancellationToken::new();
        let input = crate::tests::input();
        let record = tokio::time::timeout(
            Duration::from_secs(2),
            adapter.evaluate(&input, &crate::tests::Store(0), &token),
        )
        .await
        .unwrap()
        .unwrap();
        let DecisionDistribution::TurnAction(d) = record.distribution else {
            panic!()
        };
        assert_eq!(d.ignore, 0.);
        assert_eq!(d.respond, 1.);
        token.cancel();
        assert!(matches!(
            adapter
                .evaluate(&input, &crate::tests::Store(0), &token)
                .await,
            Err(PortError::Cancelled)
        ));
    }
    #[test]
    fn weighted_ignore_and_active_odds() {
        let mut c = config();
        assert_eq!((c.rms_dbfs_center, c.snr_db_center), (-25., 15.));
        let mut i = crate::tests::input();
        let members = [
            (
                TurnActionDistribution::new(0.15, 0.05, 0.8).unwrap(),
                true,
                EvidenceRequirement::TextOnly,
            ),
            (
                TurnActionDistribution::new(0.4, 0.4, 0.2).unwrap(),
                true,
                EvidenceRequirement::AudioOnly,
            ),
        ];
        c.member_weights = vec![1., 0.];
        c.ignore_member_weights = Some(vec![6., 2.]);
        c.ignore_bias = 2f64.ln();
        c.w_ignore_rms_dbfs = 1.;
        c.w_ignore_snr_db = -0.5;
        let a = c.fuse(&i, &members).unwrap();
        assert!((a.ignore - 0.8).abs() < 1e-10);
        c.attenuate_eot_by_active = true;
        let b = c.fuse(&i, &members).unwrap();
        assert!(
            ((a.respond / a.wait).ln() - (b.respond / b.wait).ln() - 0.8 * 3f64.ln()).abs() < 1e-9
        );
        i.evidence.audio_levels = Some(AudioLevelFeatures {
            rms_dbfs: -24.,
            snr_db: 19.,
            peak_dbfs: 0.,
        });
        let d = c.fuse(&i, &members).unwrap();
        assert!((d.ignore - sigmoid(4f64.ln() - 1.)).abs() < 1e-9);
        assert!((d.respond / d.wait - b.respond / b.wait).abs() < 1e-9);
    }
    #[test]
    fn opt_in_clamp_and_weights() {
        let mut c = config();
        for v in [0., -1., 0.11, f64::NAN] {
            c.clamp_member_probs = Some(v);
            assert!(c.validate(2).is_err());
        }
        c.clamp_member_probs = Some(0.1);
        c.validate(2).unwrap();
        assert!((c.odds(1., 0.) - 9f64.ln()).abs() < 1e-12);
        for w in [
            vec![1.],
            vec![-1., 1.],
            vec![0., f64::INFINITY],
            vec![1., 0.],
            vec![0., 0.],
        ] {
            c.ignore_member_weights = Some(w);
            assert!(
                MetaCombinerDecisionAdapter::new(vec![counting(false), counting(true)], c.clone())
                    .is_err()
            );
        }
        assert!(
            MetaCombinerDecisionAdapter::new(vec![counting(false), counting(false)], c.clone())
                .is_ok()
        );
        c.ignore_bias = f64::NAN;
        assert!(c.validate(2).is_err());
    }

    struct TypedCounting(
        FixedSilenceDecision,
        std::sync::atomic::AtomicUsize,
        DecisionModelSpec,
    );
    #[async_trait]
    impl TurnDecisionPort for TypedCounting {
        fn models_ignore(&self) -> bool {
            false
        }
        fn spec(&self) -> &DecisionModelSpec {
            &self.2
        }
        async fn evaluate(
            &self,
            i: &DecisionInput,
            s: &dyn AudioStore,
            c: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.0.evaluate(i, s, c).await
        }
    }

    #[tokio::test]
    async fn prefetch_audio_runs_audio_member_once_and_reuses_in_evaluate() {
        let mk = |req| {
            let mut spec = FixedSilenceDecision::new(1).spec().clone();
            spec.required_evidence = req;
            Arc::new(TypedCounting(
                FixedSilenceDecision::new(1),
                Default::default(),
                spec,
            ))
        };
        let text = mk(EvidenceRequirement::TextOnly);
        let audio = mk(EvidenceRequirement::AudioOnly);
        let adapter =
            MetaCombinerDecisionAdapter::new(vec![text.clone(), audio.clone()], config()).unwrap();
        let store = crate::tests::Store(0);
        let token = CancellationToken::new();
        let i = crate::tests::input();
        adapter.prefetch_audio(&i, &store, &token).await.unwrap();
        assert_eq!(audio.1.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(text.1.load(std::sync::atomic::Ordering::SeqCst), 0);
        // Second prefetch on same audio span is a no-op.
        adapter.prefetch_audio(&i, &store, &token).await.unwrap();
        assert_eq!(audio.1.load(std::sync::atomic::Ordering::SeqCst), 1);
        // Evaluate consumes prefetched audio prediction without re-running audio member.
        adapter.evaluate(&i, &store, &token).await.unwrap();
        assert_eq!(audio.1.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(text.1.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
