use plato_distill::*;

type P = DistillationPipeline;

fn record(loss: f64) -> DistillationRecord {
    DistillationRecord {
        from_level: 4,
        to_level: 2,
        input_tile: "t".into(),
        teacher_output: "a".into(),
        student_output: "b".into(),
        loss,
        timestamp: 0,
    }
}

fn pipeline(losses: &[f64]) -> P {
    let mut p = P::new(DistillationConfig {
        min_samples: 3,
        ..Default::default()
    });
    losses.iter().for_each(|&l| p.record(record(l)));
    p
}

#[test]
fn kl_of_disjoint_or_bad_inputs_is_never_zero() {
    assert_eq!(
        P::compute_kl_divergence(&[1.0, 0.0], &[0.0, 1.0]),
        f64::INFINITY
    );
    for (p, q) in [
        (vec![], vec![]),
        (vec![1.0], vec![0.5, 0.5]),
        (vec![f64::NAN], vec![1.0]),
    ] {
        assert!(P::compute_kl_divergence(&p, &q).is_nan(), "{p:?} {q:?}");
    }
}

#[test]
fn temperature_scale_handles_large_and_bad_logits() {
    let p = pipeline(&[]);
    assert_eq!(p.temperature_scale(&[2000.0, 0.0]), vec![1.0, 0.0]);
    assert!(p
        .temperature_scale(&[f64::NAN, 0.0])
        .iter()
        .all(|x| x.is_nan()));
}

#[test]
fn loss_counts_characters_and_needs_text() {
    assert_eq!(P::compute_loss("é", ""), 1.0);
    assert!(P::compute_loss("", "").is_nan());
}

#[test]
fn promotion_looks_at_the_recent_mean_and_bad_values() {
    assert!(!pipeline(&[0.9, 0.9, 0.01]).is_ready_for_promotion(2, 0.2));
    assert!(pipeline(&[0.9, 0.1, 0.1, 0.1]).is_ready_for_promotion(2, 0.2));
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        let p = pipeline(&[0.1, 0.1, bad]);
        assert!(!p.is_ready_for_promotion(2, 0.2), "{bad}");
        assert!(p.stats().avg_loss.is_nan());
        assert_eq!(p.best_student_for(2).unwrap().loss, 0.1);
        assert_eq!(p.trend(3), TrendDirection::Degrading);
    }
}

#[test]
fn gain_is_first_loss_minus_latest() {
    let gain = |l: &[f64]| pipeline(l).knowledge_transfers()[0].accuracy_gain;
    assert!((gain(&[0.8, 0.5, 0.3]) - 0.5).abs() < 1e-12);
    assert!(gain(&[0.2]).is_nan());
}

#[test]
fn stats_show_the_trend_and_a_bad_record_survives_saving() {
    assert_eq!(
        pipeline(&[0.1, 0.9]).stats().loss_trend,
        TrendDirection::Degrading
    );
    let text = serde_json::to_string(&pipeline(&[f64::NAN])).unwrap();
    let back: P = serde_json::from_str(&text).unwrap();
    assert!(back.history[0].loss.is_nan());
}
