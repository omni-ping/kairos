use std::sync::Arc;
use turn_domain::{
    AudioSpan, DecisionSchema, SampleIndex, StreamEpoch, StreamId, TranscriptRevision,
};
use turn_ports::*;

#[test]
fn all_ports_support_dynamic_dispatch() {
    fn shared<T: Send + Sync>() {}
    fn owned<T: Send>() {}
    owned::<Box<dyn AudioSource>>();
    owned::<Box<dyn VadPort>>();
    owned::<Box<dyn SttSession>>();
    shared::<Arc<dyn AudioStore>>();
    shared::<Arc<dyn BatchSttPort>>();
    shared::<Arc<dyn StreamingSttPort>>();
    shared::<Arc<dyn TurnDecisionPort>>();
    shared::<Arc<dyn ClockPort>>();
    shared::<Arc<dyn WorkflowStrategy>>();
    shared::<Arc<dyn ResponderPort>>();
    shared::<Arc<dyn TraceSink>>();
}

fn span() -> AudioSpan {
    AudioSpan::new(
        StreamId("mic".into()),
        StreamEpoch(0),
        SampleIndex(0),
        SampleIndex(320),
    )
    .unwrap()
}

#[test]
fn evidence_requires_all_declared_modalities_and_allows_extra_data() {
    use EvidenceRequirement::*;
    let transcript = TranscriptRevision {
        revision: 1,
        covered_audio: span(),
        text: "hello".into(),
        stable_prefix_len: 5,
        is_final: true,
        diagnostics: Default::default(),
    };
    for (required_evidence, expected) in [
        (TextOnly, [false, true, false, true]),
        (AudioOnly, [false, false, true, true]),
        (Multimodal, [false, false, false, true]),
    ] {
        let spec = DecisionModelSpec {
            model_id: "test".into(),
            model_version: "1".into(),
            question_version: "1".into(),
            required_evidence,
            supported_schemas: vec![DecisionSchema::TurnAction],
        };
        for ((text, audio), valid) in [(false, false), (true, false), (false, true), (true, true)]
            .into_iter()
            .zip(expected)
        {
            let evidence = TurnEvidence {
                audio_levels: None,
                transcript: text.then(|| transcript.clone()),
                audio_span: audio.then(span),
                live_audio_span: None,
                max_audio_tail_ms: Some(6000),
            };
            let result = validate_evidence(&spec, &evidence);
            assert!(
                matches!(
                    (valid, &result),
                    (true, Ok(())) | (false, Err(PortError::InvalidInput(_)))
                ),
                "{required_evidence:?} text={text} audio={audio}: {result:?}"
            );
        }
    }
}

#[test]
fn lease_unpins_once_on_drop() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let releases = Arc::new(AtomicUsize::new(0));
    let count = releases.clone();
    let lease = AudioLease::new(span(), move || {
        count.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(lease.span, span());
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    drop(lease);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
}

#[test]
fn cloned_vad_observation_preserves_the_owned_span_and_scores() {
    let observation = VadObservation {
        span: span(),
        speech_prob: 0.75,
        rms_dbfs: -18.0,
    };
    assert_eq!(observation.clone(), observation);
}

struct LegacyResponder;
#[async_trait::async_trait]
impl ResponderPort for LegacyResponder {
    async fn commit_turn(
        &self,
        _: turn_domain::TurnId,
        _: Option<&str>,
        _: &AudioSpan,
    ) -> Result<(), PortError> {
        Ok(())
    }
    async fn duck(&self, _: u64) -> Result<(), PortError> {
        Ok(())
    }
    async fn unduck(&self, _: u64) -> Result<(), PortError> {
        Ok(())
    }
    async fn stop(&self, _: u64) -> Result<String, PortError> {
        Ok(String::new())
    }
}

#[tokio::test]
async fn responders_without_revocable_support_accept_prepare_and_cancel() {
    let responder: Arc<dyn ResponderPort> = Arc::new(LegacyResponder);
    let turn = turn_domain::TurnId(7);
    assert_eq!(
        responder.prepare_turn(turn, Some("hello"), &span()).await,
        Ok(())
    );
    assert_eq!(responder.cancel_prepared(turn).await, Ok(()));
}

#[test]
fn legacy_evidence_omits_absent_levels_and_round_trips_present_levels() {
    let mut evidence: TurnEvidence = serde_json::from_str("{}").unwrap();
    assert!(evidence.audio_levels.is_none());
    assert!(
        serde_json::to_value(&evidence)
            .unwrap()
            .get("audio_levels")
            .is_none()
    );
    evidence.audio_levels = turn_domain::extract_audio_levels(&[1000; 320], &[]);
    let decoded: TurnEvidence =
        serde_json::from_value(serde_json::to_value(&evidence).unwrap()).unwrap();
    assert_eq!(decoded.audio_levels, evidence.audio_levels);
}
