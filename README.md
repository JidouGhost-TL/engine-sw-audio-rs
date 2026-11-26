# engine-sw-audio

**Zero-dependency, pure Rust parser, software synthesizer, and byte-exact golden-tested emulator for the Engine Software / Bob Koon EIRE v2.0 GBA sound engine (Game Boy Advance).**

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![no_std](https://img.shields.io/badge/no__std-compatible-success.svg)](#features)

> **Looking for a ready-to-use CLI?** You can scan GBA ROMs, extract WAV samples, and compile SoundFont 2.04 (.sf2) banks directly from the command line using our **[gbakit](https://github.com/JidouGhost-TL/gbakit)** toolkit (`gbakit audio scan`, `gbakit audio export`, `gbakit audio soundfont`).

The **EIRE** engine (`Evolving Interactive Rudimentary Engine - Version 2.0; Written by Bob Koon`) was created by **Bob Koon** at Engine Software. Its ARM software mixer powered *Wade Hixton's Counter Punch* and 64 further GBA titles identified by sweeping the full 3,377-ROM corpus for the ARM mixer signature.

---

## Features

- **Zero External Dependencies**: Pure Rust with no dependencies in `[dependencies]`, `#![deny(unsafe_code)]`.
- **`#![no_std]` Compatible**: Ready for embedded targets and WASM runtimes (`alloc` optional).
- **Dual Synthesis Engines**:
  - **`AccuracySynth`**: Bit-exact emulation of EIRE's ARM stereo/mono mixer — signed 8-bit PCM (`ldrsb`), 16-bit fractional phase (`strh`), handler-chain loop/one-shot semantics, and the runtime clamp LUT (`clamp((acc >> 6) >> 1)`).
  - **`StudioSynth`**: Renders at 48,000 Hz, 32-bit floating-point precision with a compile-time L1-resident padded Lanczos-3 polyphase LUT (256 phases, 64-byte aligned), Q32.32 interior-run stepping, a general Lanczos-`a` fallback, and equal-power stereo panning.
- **Byte-Exact mGBA ARM Golden Tested**: 1,728 / 1,728 output bytes verified strictly byte-for-byte (`assert_eq!`, 0 tolerance) across both distinct EIRE revisions discovered in the 3,377-ROM GBA corpus.

---

## Supported EIRE Engine Revisions

Auditing all 3,377 GBA ROMs identified exactly 65 ROMs containing the EIRE ARM mixer. The ARM stereo and mono mixers are byte-identical (after masking the IWRAM driver-state literal) across all 65; two Thumb sequencer revisions are distinguished by register allocation in the pitch/volume calculator.

| Revision | Corpus Share | Thumb Calculator | ARM Mixer |
|---|---|---|---|
| `EngineSwVersion::V20Standard` | 55 ROMs (e.g. *Wade Hixton's Counter Punch*, *Cartoon Network Block Party*) | `push {r4, r5, r6, lr}`, envelope volume in `r5` | Signed `i8`, phase `strh`, LUT `>> 6` then `>> 1` |
| `EngineSwVersion::V20AltRegisters` | 10 ROMs (e.g. *Star Wars - Flight of the Falcon*) | `push {r4, r5, r6, r7, lr}`, envelope volume in `r6` | Identical to `V20Standard` |

Only four ROMs carry the textual EIRE banner; the other 61 share the identical normalized ARM mixer without the banner. Several titles historically associated with Engine Software (*Santa Claus Jr.*, *Maya the Bee*, *Bibi Blocksberg*, most *Power Rangers* releases, *Smashing Drive*) instead use Shin'en GAX or Nintendo M4A and are not part of this engine family.

---

## Quickstart

```rust
use engine_sw_audio::{AccuracySynth, EngineSwLoopMode, EngineSwVoice};

let pcm: &[i8] = &[0, 32, 64, 96, 127, 96, 64, 32];
let mut voice = EngineSwVoice::with_raw_params(
    0x0001_0000, // 1:1 pitch (Q16.16)
    256,         // vol_left
    256,         // vol_right
    EngineSwLoopMode::Forward,
    8,           // loop_length
);
let mut acc_l = [0i32; 64];
let mut acc_r = [0i32; 64];
AccuracySynth::mix_voice_stereo(pcm, &mut voice, &mut acc_l, &mut acc_r);
let mut out_l = [0i8; 64];
let mut out_r = [0i8; 64];
AccuracySynth::clamp_stereo(&acc_l, &acc_r, &mut out_l, &mut out_r);
```

---

## Golden Test Methodology

Every mixing path in `AccuracySynth` is verified byte-for-byte against real ARM execution in headless `libmgba.so.0.10`:

1. The unmodified retail ARM stereo/mono mixer is extracted from a representative ROM of each revision (for verification only; no retail code or copyrighted audio is committed).
2. A clean-room stub ROM copies that mixer to IWRAM, builds the same clamp LUT the retail driver generates at runtime, and feeds it synthetic deterministic waveforms (ramps, fractional resampling, loop wrap, one-shot termination with its last-sample-repeat quirk, multi-voice saturation, and `-128/+127` extrema).
3. The exact DMA output bytes are captured into `tests/golden/*.bin` fixtures (20 golden files, 1,728 bytes total across both revisions) and asserted with strict `assert_eq!` in `tests/golden_tests.rs`.

---

## Benchmarks

```sh
cargo bench --bench bench_audio
```

| Benchmark | Throughput |
|---|---:|
| `AccuracySynth::mix_voice_stereo` (1:1, 1,024f) | ~3.18 GSamples/s |
| `AccuracySynth::mix_voice_stereo` (resampled, 1,024f) | ~1.43 GSamples/s |
| `AccuracySynth::mix_voice_mono` (1:1, 1,024f) | ~5.61 GSamples/s |
| `AccuracySynth::clamp_stereo` (1,024f) | ~7.85 GSamples/s |
| `StudioSynth::render_voice_f32` (48 kHz Lanczos-3, 1,024f) | ~417 MSamples/s |

---

## Community & Support

Come discuss the wonders of GBA RE, modding, etc. — also the best way to report issues or bugs, or ask for help on your own project: https://discord.gg/khwxFSVNrS

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))
