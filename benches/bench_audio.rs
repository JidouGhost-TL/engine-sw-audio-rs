use std::hint::black_box;
use std::time::Instant;

#[cfg(feature = "alloc")]
use engine_sw_audio::{build_sf2, export_wav, SAMPLE_HEADER_SIZE};
use engine_sw_audio::{
    AccuracySynth, EireRom, EngineSwLoopMode, EngineSwSampleView, EngineSwVersion, EngineSwVoice,
    StudioSynth, GBA_ROM_BASE, MUSIC_BANK_MAGIC, PLAY_OFFSET_DELTA, SFX_ENTRY_SIZE, SIG_MONO_INIT,
    SIG_PITCH_TABLE, SIG_SONG_LOAD,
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

    // Synthetic Mono DirectSound A EIRE ROM for detect/parse/export benchmarks.
    let mut rom = vec![0u8; 64 * 1024];
    let init_off = 0x0800usize;
    let var_off = init_off - 0x314;
    rom[var_off..var_off + 2].copy_from_slice(&0x2D10u16.to_le_bytes());
    rom[var_off + 6..var_off + 8].copy_from_slice(&0x2010u16.to_le_bytes());
    rom[init_off..init_off + SIG_MONO_INIT.len()].copy_from_slice(&SIG_MONO_INIT);
    let play_off = init_off + PLAY_OFFSET_DELTA;
    rom[play_off..play_off + SIG_SONG_LOAD.len()].copy_from_slice(&SIG_SONG_LOAD);
    rom[0x0C00..0x0C00 + SIG_PITCH_TABLE.len()].copy_from_slice(&SIG_PITCH_TABLE);

    let mb = 0x1000usize;
    rom[mb..mb + 2].copy_from_slice(&MUSIC_BANK_MAGIC);
    rom[mb + 2] = 1;
    rom[mb + 3] = 1;
    let s0 = mb + 8;
    rom[s0..s0 + 4].copy_from_slice(&1024u32.to_le_bytes());
    rom[s0 + 12] = 64;
    let song0_rel = 0x500usize;
    rom[mb + 4..mb + 8].copy_from_slice(&(song0_rel as u32).to_le_bytes());
    let sng = mb + song0_rel;
    rom[sng] = 4;
    rom[sng + 1] = 1;
    rom[sng + 3] = 1;
    rom[sng + 4] = 6;
    rom[sng + 5] = 125;
    let pat = sng + 12;
    rom[pat..pat + 2].copy_from_slice(&4u16.to_le_bytes());
    let sb = 0x4000usize;
    let sfx_ptr = GBA_ROM_BASE + (sb as u32);
    rom[0x0100..0x0104].copy_from_slice(&sfx_ptr.to_le_bytes());
    let mut cur_off = (4 * SFX_ENTRY_SIZE) as u32;
    for i in 0..4 {
        let ep = sb + i * SFX_ENTRY_SIZE;
        rom[ep..ep + 4].copy_from_slice(&cur_off.to_le_bytes());
        rom[ep + 4..ep + 8].copy_from_slice(&256u32.to_le_bytes());
        rom[ep + 8..ep + 12].copy_from_slice(&10_512u32.to_le_bytes());
        cur_off += 256;
    }

    bench(
        "EngineSwVersion::detect_from_bytes (64 KiB ROM)",
        64 * 1024,
        10_000,
        || {
            black_box(EngineSwVersion::detect_from_bytes(black_box(&rom)));
        },
    );

    bench(
        "EireRom::parse (64 KiB Mono EIRE ROM)",
        64 * 1024,
        5_000,
        || {
            let parsed = EireRom::parse(black_box(&rom));
            black_box(parsed.is_ok());
        },
    );

    #[cfg(feature = "alloc")]
    {
        let parsed = EireRom::parse(&rom).expect("synthetic ROM parses");
        let raw_pcm = &rom[s0 + SAMPLE_HEADER_SIZE..s0 + SAMPLE_HEADER_SIZE + 1024];
        bench("export_wav (1,024 samples)", 1024, 20_000, || {
            let wav = export_wav(black_box(raw_pcm), 8_363);
            black_box(wav.is_ok());
        });

        bench("build_sf2 (music + SFX bank)", 2048, 5_000, || {
            let sf2 = build_sf2(black_box(&parsed), "BENCH");
            black_box(sf2.is_ok());
        });
    }
}
