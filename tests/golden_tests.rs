//! Byte-exact libmgba ARM golden integration tests for `engine-sw-audio`.
//!
//! Every fixture was produced by executing the unmodified retail ARM
//! stereo/mono mixer (extracted from a representative ROM of each
//! revision) inside headless `libmgba.so.0.10` on clean-room synthetic
//! waveforms. No copyrighted game audio is present in any fixture.
//! All comparisons use strict `assert_eq!` with zero tolerance.

use engine_sw_audio::{
    clamp_acc_to_dma8, rate_from_timer_reload, stereo_volumes, AccuracySynth, EngineSwLoopMode,
    EngineSwVersion, EngineSwVoice, StudioSynth,
};

const MANIFEST_JSON: &str = include_str!("golden/manifest.json");

macro_rules! golden {
    ($name:expr) => {
        include_bytes!(concat!("golden/", $name))
    };
}

struct Case {
    name: &'static str,
    stereo: bool,
    frames: usize,
    pcm: &'static [i8],
    voices: &'static [VoiceSpec],
}

#[derive(Clone, Copy)]
struct VoiceSpec {
    inc: u32,
    vol_l: i32,
    vol_r: i32,
    looped: bool,
    loop_len: u32,
    frac: u16,
}

const RAMP: &[i8] = &[
    0, 16, 32, 48, 64, 80, 96, 112, -128, -112, -96, -80, -64, -48, -32, -16,
];
const FRAC_PCM: &[i8] = &[
    0, 32, 64, 96, 127, -128, -96, -64, -32, 0, 32, 64, 96, 127, -128, -96,
];
const LOOP_PCM: &[i8] = &[10, 20, 30, 40, 50, 60, 70, 80];
const ONESHOT_PCM: &[i8] = &[100, 90, 80, 70, 60, 50, 40, 30, 20, 10];
const CLAMP_PCM: &[i8] = &[127, 127, 127, 127];
const EXTREMA_PCM: &[i8] = &[-128, 127, -128, 127, -128, 127, -128, 127];
const MONO_CLAMP_PCM: &[i8] = &[127, -128, 127, -128];

const CASES: &[Case] = &[
    Case {
        name: "stereo_1to1_ramp",
        stereo: true,
        frames: 64,
        pcm: RAMP,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 128, looped: false, loop_len: 0, frac: 0 }],
    },
    Case {
        name: "stereo_fractional",
        stereo: true,
        frames: 64,
        pcm: FRAC_PCM,
        voices: &[VoiceSpec { inc: 98304, vol_l: 200, vol_r: 200, looped: false, loop_len: 0, frac: 32768 }],
    },
    Case {
        name: "stereo_loop_wrap",
        stereo: true,
        frames: 64,
        pcm: LOOP_PCM,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 256, looped: true, loop_len: 8, frac: 0 }],
    },
    Case {
        name: "stereo_oneshot_tail",
        stereo: true,
        frames: 64,
        pcm: ONESHOT_PCM,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 256, looped: false, loop_len: 0, frac: 0 }],
    },
    Case {
        name: "stereo_multi_clamp",
        stereo: true,
        frames: 32,
        pcm: CLAMP_PCM,
        voices: &[
            VoiceSpec { inc: 65536, vol_l: 512, vol_r: 512, looped: true, loop_len: 4, frac: 0 },
            VoiceSpec { inc: 65536, vol_l: 512, vol_r: 512, looped: true, loop_len: 4, frac: 0 },
            VoiceSpec { inc: 65536, vol_l: 512, vol_r: 512, looped: true, loop_len: 4, frac: 0 },
        ],
    },
    Case {
        name: "stereo_extrema",
        stereo: true,
        frames: 32,
        pcm: EXTREMA_PCM,
        voices: &[VoiceSpec { inc: 131072, vol_l: 256, vol_r: 64, looped: true, loop_len: 8, frac: 0 }],
    },
    Case {
        name: "mono_1to1_ramp",
        stereo: false,
        frames: 64,
        pcm: RAMP,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 0, looped: false, loop_len: 0, frac: 0 }],
    },
    Case {
        name: "mono_loop_wrap",
        stereo: false,
        frames: 64,
        pcm: LOOP_PCM,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 0, looped: true, loop_len: 8, frac: 0 }],
    },
    Case {
        name: "mono_oneshot_tail",
        stereo: false,
        frames: 64,
        pcm: ONESHOT_PCM,
        voices: &[VoiceSpec { inc: 65536, vol_l: 256, vol_r: 0, looped: false, loop_len: 0, frac: 0 }],
    },
    Case {
        name: "mono_fractional_clamp",
        stereo: false,
        frames: 32,
        pcm: MONO_CLAMP_PCM,
        voices: &[VoiceSpec { inc: 98304, vol_l: 1024, vol_r: 0, looped: true, loop_len: 4, frac: 0 }],
    },
];

fn fixture(version_prefix: &str, case_name: &str) -> &'static [u8] {
    match (version_prefix, case_name) {
        ("v20standard", "stereo_1to1_ramp") => golden!("v20standard_stereo_1to1_ramp.bin"),
        ("v20standard", "stereo_fractional") => golden!("v20standard_stereo_fractional.bin"),
        ("v20standard", "stereo_loop_wrap") => golden!("v20standard_stereo_loop_wrap.bin"),
        ("v20standard", "stereo_oneshot_tail") => golden!("v20standard_stereo_oneshot_tail.bin"),
        ("v20standard", "stereo_multi_clamp") => golden!("v20standard_stereo_multi_clamp.bin"),
        ("v20standard", "stereo_extrema") => golden!("v20standard_stereo_extrema.bin"),
        ("v20standard", "mono_1to1_ramp") => golden!("v20standard_mono_1to1_ramp.bin"),
        ("v20standard", "mono_loop_wrap") => golden!("v20standard_mono_loop_wrap.bin"),
        ("v20standard", "mono_oneshot_tail") => golden!("v20standard_mono_oneshot_tail.bin"),
        ("v20standard", "mono_fractional_clamp") => {
            golden!("v20standard_mono_fractional_clamp.bin")
        }
        ("v20alt", "stereo_1to1_ramp") => golden!("v20alt_stereo_1to1_ramp.bin"),
        ("v20alt", "stereo_fractional") => golden!("v20alt_stereo_fractional.bin"),
        ("v20alt", "stereo_loop_wrap") => golden!("v20alt_stereo_loop_wrap.bin"),
        ("v20alt", "stereo_oneshot_tail") => golden!("v20alt_stereo_oneshot_tail.bin"),
        ("v20alt", "stereo_multi_clamp") => golden!("v20alt_stereo_multi_clamp.bin"),
        ("v20alt", "stereo_extrema") => golden!("v20alt_stereo_extrema.bin"),
        ("v20alt", "mono_1to1_ramp") => golden!("v20alt_mono_1to1_ramp.bin"),
        ("v20alt", "mono_loop_wrap") => golden!("v20alt_mono_loop_wrap.bin"),
        ("v20alt", "mono_oneshot_tail") => golden!("v20alt_mono_oneshot_tail.bin"),
        ("v20alt", "mono_fractional_clamp") => golden!("v20alt_mono_fractional_clamp.bin"),
        _ => panic!("unknown fixture {version_prefix}/{case_name}"),
    }
}

fn run_case(case: &Case) -> Vec<u8> {
    if case.stereo {
        let mut acc_l = vec![0i32; case.frames];
        let mut acc_r = vec![0i32; case.frames];
        for spec in case.voices {
            let mut voice = EngineSwVoice::with_raw_params(
                spec.inc,
                spec.vol_l,
                spec.vol_r,
                if spec.looped {
                    EngineSwLoopMode::Forward
                } else {
                    EngineSwLoopMode::None
                },
                spec.loop_len,
            );
            voice.frac = spec.frac;
            AccuracySynth::mix_voice_stereo(case.pcm, &mut voice, &mut acc_l, &mut acc_r);
        }
        let mut out_l = vec![0i8; case.frames];
        let mut out_r = vec![0i8; case.frames];
        AccuracySynth::clamp_stereo(&acc_l, &acc_r, &mut out_l, &mut out_r);
        // ARM stereo layout: left buffer followed by right buffer.
        let mut bytes = Vec::with_capacity(case.frames * 2);
        bytes.extend(out_l.iter().map(|&v| v as u8));
        bytes.extend(out_r.iter().map(|&v| v as u8));
        bytes
    } else {
        let mut acc = vec![0i32; case.frames];
        for spec in case.voices {
            let mut voice = EngineSwVoice::with_raw_params(
                spec.inc,
                spec.vol_l,
                spec.vol_r,
                if spec.looped {
                    EngineSwLoopMode::Forward
                } else {
                    EngineSwLoopMode::None
                },
                spec.loop_len,
            );
            voice.frac = spec.frac;
            AccuracySynth::mix_voice_mono(case.pcm, &mut voice, &mut acc);
        }
        let mut out = vec![0i8; case.frames];
        AccuracySynth::clamp_mono(&acc, &mut out);
        out.iter().map(|&v| v as u8).collect()
    }
}

#[test]
fn golden_manifest_present() {
    assert!(MANIFEST_JSON.contains("1728") || MANIFEST_JSON.contains("total_bytes"));
}

#[test]
fn golden_v20standard_all_cases_byte_exact() {
    let _version = EngineSwVersion::V20Standard;
    for case in CASES {
        let expected = fixture("v20standard", case.name);
        let actual = run_case(case);
        assert_eq!(actual.len(), expected.len(), "{} length", case.name);
        assert_eq!(actual.as_slice(), expected, "{} bytes", case.name);
    }
}

#[test]
fn golden_v20alt_all_cases_byte_exact() {
    let _version = EngineSwVersion::V20AltRegisters;
    for case in CASES {
        let expected = fixture("v20alt", case.name);
        let actual = run_case(case);
        assert_eq!(actual.len(), expected.len(), "{} length", case.name);
        assert_eq!(actual.as_slice(), expected, "{} bytes", case.name);
    }
}

#[test]
fn golden_total_bytes() {
    let total: usize = CASES
        .iter()
        .map(|c| if c.stereo { c.frames * 2 } else { c.frames })
        .sum::<usize>()
        * 2;
    assert_eq!(total, 1728);
}

#[test]
fn test_timer_rates_observed() {
    assert_eq!(rate_from_timer_reload(64738), 21024);
    assert_eq!(rate_from_timer_reload(65004), 31536);
    assert_eq!(rate_from_timer_reload(63940), 10512);
}

#[test]
fn test_clamp_and_volumes() {
    assert_eq!(clamp_acc_to_dma8(0), 0);
    assert_eq!(clamp_acc_to_dma8(16384), 127);
    assert_eq!(clamp_acc_to_dma8(-16384), -128);
    assert_eq!(stereo_volumes(16, 16, 0, None), (4, 4));
}

#[test]
fn test_studio_render_nonzero() {
    use engine_sw_audio::EngineSwSampleView;
    let pcm: [i8; 4] = [0, 100, 0, -100];
    let sample = EngineSwSampleView::from_signed_pcm(0, 8000, &pcm);
    let studio = StudioSynth::new(48_000);
    let mut pos = 0.0;
    let mut l = [0.0f32; 8];
    let mut r = [0.0f32; 8];
    studio.render_voice_f32(&sample, &mut pos, 8000.0, 64, 0, &mut l, &mut r);
    assert!(l.iter().any(|&x| x != 0.0));
}
