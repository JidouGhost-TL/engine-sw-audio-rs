# engine-sw-audio

**Zero-dependency, pure Rust parser, tracker row decoder, WAV16/SF2 exporter, software synthesizer, and byte-exact golden-tested emulator for the Engine Software / Bob Koon EIRE GBA sound engine (Stereo v2.0 & Mono DirectSound A).**

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![no_std](https://img.shields.io/badge/no__std-compatible-success.svg)](#features)
[![MSRV](https://img.shields.io/badge/MSRV-1.81%2B-informational.svg)](#features)

> **Looking for a ready-to-use CLI?** You can scan GBA ROMs, extract WAV samples, and compile SoundFont 2.04 (.sf2) banks directly from the command line using our **[gbakit](https://github.com/JidouGhost-TL/gbakit)** toolkit (`gbakit audio scan`, `gbakit audio export`, `gbakit audio soundfont`).

The **EIRE** engine (`Evolving Interactive Rudimentary Engine - Version 2.0; Written by Bob Koon`) was created by **Bob Koon** at Engine Software and shipped across both Stereo (dual DirectSound FIFO A+B) and Mono DirectSound A (single FIFO A) GBA titles.

---

## Features

- **Zero External Dependencies**: Pure Rust with no dependencies in `[dependencies]`, `#![forbid(unsafe_code)]`, Rust 1.81 MSRV.
- **`#![no_std]` Compatible**: Ready for embedded targets and WASM runtimes (`alloc` optional).
- **Unified Zero-String Binary Detection** (`EngineSwVersion::detect_from_bytes`): 4-byte-aligned `chunks_exact(4)` single-`u32` pre-filtering across Stereo EIRE v2.0 (`V20Standard`, `V20AltRegisters`) and Mono DirectSound A EIRE (`Mono16Ch`, `Mono8Ch`).
- **ROM Bank & Sequence Parser** (`EireRom`, `decode_row`): Zero-allocation `#![no_std]` parser for `0x21 0x01` XM-derived music banks (124-byte instrument headers, 12-point volume/panning envelopes, deduplicated bitmask-packed row pools, songs, and patterns) and 12-byte contiguous SFX banks.
- **Hardened WAV16 & SoundFont 2.04 Export** (`alloc`): Single-allocation SIMD-friendly `export_wav` and `build_sf2` with ROM-offset deduplication, `MAX_TOTAL_PCM_BYTES` (32 MiB) cap, and strict checked container arithmetic.
- **Dual Synthesis Engines**:
  - **`AccuracySynth`**: Bit-exact emulation of EIRE's ARM stereo/mono mixer — signed 8-bit PCM (`ldrsb`), 16-bit fractional phase (`strh`), handler-chain loop/one-shot semantics, and the runtime clamp LUT (`clamp((acc >> 6) >> 1)`).
  - **`StudioSynth`**: Renders at 48,000 Hz, 32-bit floating-point precision with a compile-time L1-resident padded Lanczos-3 polyphase LUT (256 phases, 64-byte aligned), Q32.32 interior-run stepping, a general Lanczos-`a` fallback, and equal-power stereo panning.
- **Byte-Exact mGBA ARM Golden Tested**: 1,728 / 1,728 output bytes verified strictly byte-for-byte (`assert_eq!`, 0 tolerance) against headless `libmgba` ARM execution.

---

## Supported EIRE Engine Revisions

| Revision | DirectSound Mode | Voice Stride / Chain | Max Channels |
|---|---|---|---|
| `EngineSwVersion::V20Standard` | Stereo (FIFO A + B) | `0x4C` × 3 blocks/voice | 16 |
| `EngineSwVersion::V20AltRegisters` | Stereo (FIFO A + B, alt Thumb regs) | `0x4C` × 3 blocks/voice | 16 |
| `EngineSwVersion::Mono16Ch` | Mono DirectSound A (`SOUNDCNT_H = 0x0B0C`) | `0x4C` × 1 block/voice | 16 |
| `EngineSwVersion::Mono8Ch` | Mono DirectSound A (`SOUNDCNT_H = 0x0B0C`) | `0x4C` × 1 block/voice | 8 (4 music + 4 SFX) |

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
| `AccuracySynth::mix_voice_stereo` (1:1, 1,024f) | ~3.27 GSamples/s |
| `AccuracySynth::mix_voice_stereo` (resampled, 1,024f) | ~1.72 GSamples/s |
| `AccuracySynth::mix_voice_mono` (1:1, 1,024f) | ~6.06 GSamples/s |
| `AccuracySynth::clamp_stereo` (1,024f) | ~8.78 GSamples/s |
| `StudioSynth::render_voice_f32` (48 kHz Lanczos-3, 1,024f) | ~470 MSamples/s |
| `EngineSwVersion::detect_from_bytes` (64 KiB ROM) | ~12.92 GB/s |
| `EireRom::parse` (64 KiB Mono EIRE ROM) | ~5.74 GB/s |
| `export_wav` (1,024 samples) | ~25.89 GSamples/s |
| `build_sf2` (music + SFX bank) | ~4.21 GSamples/s |

---

## Community & Support

Come discuss the wonders of GBA RE, modding, etc. — also the best way to report issues or bugs, or ask for help on your own project: https://discord.gg/khwxFSVNrS

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))
