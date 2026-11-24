use std::hint::black_box;
use std::time::Instant;

use engine_sw_audio::{
    AccuracySynth, EngineSwLoopMode, EngineSwSampleView, EngineSwVersion, EngineSwVoice,
    StudioSynth,
};

fn bench<F: FnMut()>(name: &str, frames: usize, iters: usize, mut f: F) {
    for _ in 0..100 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    println!(
        "{name:<52} {:10.2} ns/iter ({:8.2} MSamples/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        ((iters * frames) as f64 / elapsed.as_secs_f64()) / 1_000_000.0
    );
}

fn main() {
    println!("=== engine-sw-audio Audio Performance Benchmarks ===");
    let pcm: Vec<i8> = (0i32..4096)
        .map(|i| (((i % 32) - 16) * 8) as i8)
        .collect();
    let sample = EngineSwSampleView::from_signed_pcm(0, 21_024, &pcm);
    let mut acc_l = vec![0i32; 1024];
    let mut acc_r = vec![0i32; 1024];
    let mut out_l = vec![0i8; 1024];
    let mut out_r = vec![0i8; 1024];
    let iters = 100_000usize;

    bench(
        "AccuracySynth::mix_voice_stereo (1:1, 1024f)",
        1024,
        iters,
        || {
            let mut voice = EngineSwVoice::with_raw_params(
                0x0001_0000,
                256,
                256,
                EngineSwLoopMode::Forward,
                4096,
            );
            AccuracySynth::mix_voice_stereo(
                black_box(&pcm),
                &mut voice,
                &mut acc_l,
                &mut acc_r,
            );
            black_box((&acc_l, &acc_r));
        },
    );

    bench(
        "AccuracySynth::mix_voice_stereo (resampled, 1024f)",
        1024,
        iters,
        || {
            let mut voice = EngineSwVoice::with_raw_params(
                0x0001_5654,
                200,
                200,
                EngineSwLoopMode::Forward,
                4096,
            );
            voice.frac = 0x1234;
            AccuracySynth::mix_voice_stereo(
                black_box(&pcm),
                &mut voice,
                &mut acc_l,
                &mut acc_r,
            );
            black_box((&acc_l, &acc_r));
        },
    );

    bench(
        "AccuracySynth::mix_voice_mono (1:1, 1024f)",
        1024,
        iters,
        || {
            let mut voice = EngineSwVoice::with_raw_params(
                0x0001_0000,
                256,
                0,
                EngineSwLoopMode::Forward,
                4096,
            );
            AccuracySynth::mix_voice_mono(black_box(&pcm), &mut voice, &mut acc_l);
            black_box(&acc_l);
        },
    );

    bench(
        "AccuracySynth::clamp_stereo (1024f)",
        1024,
        iters,
        || {
            AccuracySynth::clamp_stereo(
                black_box(&acc_l),
                black_box(&acc_r),
                &mut out_l,
                &mut out_r,
            );
            black_box((&out_l, &out_r));
        },
    );

    let studio = StudioSynth::new(48_000);
    let mut f_l = vec![0.0f32; 1024];
    let mut f_r = vec![0.0f32; 1024];
    bench(
        "StudioSynth::render_voice_f32 (Lanczos3 48k, 1024f)",
        1024,
        5_000,
        || {
            let mut pos = 0.0f64;
            f_l.fill(0.0);
            f_r.fill(0.0);
            studio.render_voice_f32(
                black_box(&sample),
                &mut pos,
                black_box(21_024.0),
                64,
                0,
                &mut f_l,
                &mut f_r,
            );
            black_box((&f_l, &f_r));
        },
    );

    let _version = EngineSwVersion::V20Standard;
}
