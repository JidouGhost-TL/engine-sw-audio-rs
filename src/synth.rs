//! Software synthesis engines for the Engine Software / Bob Koon EIRE v2.0 engine.
//!
//! Provides two synthesis pipelines:
//! - [`AccuracySynth`]: Bit-exact emulation of EIRE's ARM software mixer
//!   (signed 8-bit PCM, 16-bit fractional phase, per-voice handler chain,
//!   and the runtime clamp LUT), verified byte-for-byte against headless
//!   `libmgba` ARM execution across both discovered revisions.
//! - [`StudioSynth`]: High-fidelity 48,000 Hz `f32` renderer with a
//!   compile-time L1-resident padded Lanczos-3 polyphase LUT, a general
//!   Lanczos-`a` fallback, and equal-power stereo panning.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::sample::{EngineSwLoopMode, EngineSwSampleView};
use crate::version::EngineSwVersion;
use crate::voice::{EngineSwHandler, EngineSwVoice};

/// Clamp an ARM mixer accumulator to a signed DirectSound DMA byte.
///
/// Reproduces the runtime-generated clamp LUT exactly: the LUT is indexed
/// by `acc >> 6` (arithmetic) and each entry is `clamp(index >> 1, -128,
/// 127)`, so the composition is a saturating `acc >> 7`-equivalent lookup.
#[inline]
#[must_use]
pub const fn clamp_acc_to_dma8(acc: i32) -> i8 {
    let idx = acc >> 6;
    let v = idx >> 1;
    if v < -128 {
        -128
    } else if v > 127 {
        127
    } else {
        v as i8
    }
}

/// Bit-exact software mixer emulating EIRE's ARM stereo/mono mixing and
/// clamp-LUT output across both discovered revisions.
#[derive(Debug, Clone)]
pub struct AccuracySynth {
    /// Output sample rate in Hz (title-configured; the mixer is rate-independent).
    pub sample_rate: u32,
    /// Master volume byte.
    pub master_volume: u8,
    /// Engine revision this synth emulates.
    pub version: EngineSwVersion,
    /// Active voices (`alloc` only).
    #[cfg(feature = "alloc")]
    pub voices: Vec<EngineSwVoice>,
}

impl Default for AccuracySynth {
    fn default() -> Self {
        Self::new(crate::freq::ENGINE_SW_MIX_RATE)
    }
}

impl AccuracySynth {
    /// Create a new `AccuracySynth` at the given rate with
    /// [`EngineSwVersion::V20Standard`].
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        Self::with_version(sample_rate, EngineSwVersion::V20Standard)
    }

    /// Create a new `AccuracySynth` for a specific [`EngineSwVersion`].
    #[must_use]
    pub fn with_version(sample_rate: u32, version: EngineSwVersion) -> Self {
        Self {
            sample_rate,
            master_volume: 128,
            version,
            #[cfg(feature = "alloc")]
            voices: Vec::new(),
        }
    }

    /// Wrap a sample position that reached or exceeded `pcm_len` using EIRE's
    /// single-subtraction loop rule.
    #[inline]
    const fn wrap_loop_pos(pcm_len: usize, loop_length: usize, new_pos: usize) -> usize {
        if loop_length > 0 && new_pos >= loop_length {
            let wrapped = new_pos - loop_length;
            if wrapped < pcm_len {
                wrapped
            } else {
                pcm_len - 1
            }
        } else {
            pcm_len - 1
        }
    }

    /// Mix one voice into stereo `i32` accumulators, exactly as the ARM
    /// stereo handler does (`ldrsb` + `mla` per frame, 16-bit phase store,
    /// single loop-wrap subtraction, one-shot finish marking).
    ///
    /// A finished one-shot voice keeps contributing its last sample for the
    /// remainder of the call, matching the raw ARM handler; the Thumb
    /// sequencer silences it before the next call by clearing `active`.
    pub fn mix_voice_stereo(
        pcm: &[i8],
        voice: &mut EngineSwVoice,
        acc_left: &mut [i32],
        acc_right: &mut [i32],
    ) {
        let len = acc_left.len().min(acc_right.len());
        if len == 0
            || pcm.is_empty()
            || !voice.active
            || voice.handler == EngineSwHandler::Silent
        {
            return;
        }
        let acc_l = &mut acc_left[..len];
        let acc_r = &mut acc_right[..len];
        let vol_l = voice.vol_left;
        let vol_r = voice.vol_right;
        let pcm_len = pcm.len();

        // Chunked 1:1 fast path: hoists all wrap/end checks out of the inner
        // loop and lets the slice iterator auto-vectorize even across loop wraps.
        if voice.inc == 0x0001_0000 && voice.frac == 0 && voice.pos < pcm_len {
            let mut off = 0usize;
            let mut pos = voice.pos;
            while off < len {
                let chunk = (pcm_len - pos).min(len - off);
                let src = &pcm[pos..pos + chunk];
                let dl = &mut acc_l[off..off + chunk];
                let dr = &mut acc_r[off..off + chunk];
                for ((&sample, l), r) in src.iter().zip(dl.iter_mut()).zip(dr.iter_mut()) {
                    let s = sample as i32;
                    *l = l.wrapping_add(s.wrapping_mul(vol_l));
                    *r = r.wrapping_add(s.wrapping_mul(vol_r));
                }
                pos += chunk;
                off += chunk;
                if pos >= pcm_len {
                    match voice.handler {
                        EngineSwHandler::Loop => {
                            pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, pos);
                        }
                        EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                            voice.finished = true;
                            pos = pcm_len - 1;
                            if off < len {
                                let tail = pcm[pos] as i32;
                                let add_l = tail.wrapping_mul(vol_l);
                                let add_r = tail.wrapping_mul(vol_r);
                                for l in &mut acc_l[off..] {
                                    *l = l.wrapping_add(add_l);
                                }
                                for r in &mut acc_r[off..] {
                                    *r = r.wrapping_add(add_r);
                                }
                            }
                            voice.pos = pos;
                            return;
                        }
                    }
                }
            }
            voice.pos = pos;
            return;
        }

        // Interior-run chunked resampled path (Q48.16 phase stepping):
        // guaranteed identical to `frac.wrapping_add(voice.inc)` whenever
        // `voice.inc < 0xFFFF_0000` (cannot overflow u32 with 16-bit frac).
        if voice.inc > 0 && voice.inc < 0xFFFF_0000 {
            let inc64 = voice.inc as u64;
            let end_phase = (pcm_len as u64) << 16;
            let mut off = 0usize;
            let mut pos = voice.pos;
            let mut frac = voice.frac as u32;

            while off < len {
                if pos < pcm_len {
                    let phase = ((pos as u64) << 16) | (frac as u64);
                    let dist = (end_phase - 1) - phase;
                    let safe = (dist / inc64) as usize;
                    if safe > 0 {
                        let chunk = safe.min(len - off);
                        let mut p = phase;
                        for (l, r) in acc_l[off..off + chunk]
                            .iter_mut()
                            .zip(acc_r[off..off + chunk].iter_mut())
                        {
                            let s = pcm[(p >> 16) as usize] as i32;
                            *l = l.wrapping_add(s.wrapping_mul(vol_l));
                            *r = r.wrapping_add(s.wrapping_mul(vol_r));
                            p = p.wrapping_add(inc64);
                        }
                        pos = (p >> 16) as usize;
                        frac = (p as u16) as u32;
                        off += chunk;
                        if off >= len {
                            break;
                        }
                    }
                }

                // Boundary frame (reaches or crosses `pcm_len`).
                let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
                acc_l[off] = acc_l[off].wrapping_add(sample.wrapping_mul(vol_l));
                acc_r[off] = acc_r[off].wrapping_add(sample.wrapping_mul(vol_r));
                let total = frac.wrapping_add(voice.inc);
                frac = total as u16 as u32;
                let new_pos = pos.saturating_add((total >> 16) as usize);
                if new_pos >= pcm_len {
                    match voice.handler {
                        EngineSwHandler::Loop => {
                            pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, new_pos);
                        }
                        EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                            voice.finished = true;
                        }
                    }
                } else {
                    pos = new_pos;
                }
                off += 1;
            }
            voice.pos = pos;
            voice.frac = frac as u16;
            return;
        }

        // Generic fallback (inc == 0 or extreme u32 wrap increments).
        let mut pos = voice.pos;
        let mut frac = voice.frac as u32;
        for (l, r) in acc_l.iter_mut().zip(acc_r.iter_mut()) {
            let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
            *l = l.wrapping_add(sample.wrapping_mul(vol_l));
            *r = r.wrapping_add(sample.wrapping_mul(vol_r));
            let total = frac.wrapping_add(voice.inc);
            frac = total as u16 as u32;
            let new_pos = pos.saturating_add((total >> 16) as usize);
            if new_pos >= pcm_len {
                match voice.handler {
                    EngineSwHandler::Loop => {
                        pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, new_pos);
                    }
                    EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                        voice.finished = true;
                    }
                }
            } else {
                pos = new_pos;
            }
        }
        voice.pos = pos;
        voice.frac = frac as u16;
    }

    /// Mix one voice into a mono `i32` accumulator, exactly as the ARM
    /// mono handler does (volume taken from the voice's left volume field).
    pub fn mix_voice_mono(pcm: &[i8], voice: &mut EngineSwVoice, acc: &mut [i32]) {
        if acc.is_empty()
            || pcm.is_empty()
            || !voice.active
            || voice.handler == EngineSwHandler::Silent
        {
            return;
        }
        let vol = voice.vol_left;
        let len = acc.len();
        let pcm_len = pcm.len();

        // Chunked 1:1 fast path.
        if voice.inc == 0x0001_0000 && voice.frac == 0 && voice.pos < pcm_len {
            let mut off = 0usize;
            let mut pos = voice.pos;
            while off < len {
                let chunk = (pcm_len - pos).min(len - off);
                let src = &pcm[pos..pos + chunk];
                for (&sample, slot) in src.iter().zip(acc[off..off + chunk].iter_mut()) {
                    *slot = slot.wrapping_add((sample as i32).wrapping_mul(vol));
                }
                pos += chunk;
                off += chunk;
                if pos >= pcm_len {
                    match voice.handler {
                        EngineSwHandler::Loop => {
                            pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, pos);
                        }
                        EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                            voice.finished = true;
                            pos = pcm_len - 1;
                            if off < len {
                                let add = (pcm[pos] as i32).wrapping_mul(vol);
                                for slot in &mut acc[off..] {
                                    *slot = slot.wrapping_add(add);
                                }
                            }
                            voice.pos = pos;
                            return;
                        }
                    }
                }
            }
            voice.pos = pos;
            return;
        }

        // Interior-run chunked resampled path.
        if voice.inc > 0 && voice.inc < 0xFFFF_0000 {
            let inc64 = voice.inc as u64;
            let end_phase = (pcm_len as u64) << 16;
            let mut off = 0usize;
            let mut pos = voice.pos;
            let mut frac = voice.frac as u32;

            while off < len {
                if pos < pcm_len {
                    let phase = ((pos as u64) << 16) | (frac as u64);
                    let dist = (end_phase - 1) - phase;
                    let safe = (dist / inc64) as usize;
                    if safe > 0 {
                        let chunk = safe.min(len - off);
                        let mut p = phase;
                        for slot in &mut acc[off..off + chunk] {
                            let s = pcm[(p >> 16) as usize] as i32;
                            *slot = slot.wrapping_add(s.wrapping_mul(vol));
                            p = p.wrapping_add(inc64);
                        }
                        pos = (p >> 16) as usize;
                        frac = (p as u16) as u32;
                        off += chunk;
                        if off >= len {
                            break;
                        }
                    }
                }

                let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
                acc[off] = acc[off].wrapping_add(sample.wrapping_mul(vol));
                let total = frac.wrapping_add(voice.inc);
                frac = total as u16 as u32;
                let new_pos = pos.saturating_add((total >> 16) as usize);
                if new_pos >= pcm_len {
                    match voice.handler {
                        EngineSwHandler::Loop => {
                            pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, new_pos);
                        }
                        EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                            voice.finished = true;
                        }
                    }
                } else {
                    pos = new_pos;
                }
                off += 1;
            }
            voice.pos = pos;
            voice.frac = frac as u16;
            return;
        }

        let mut pos = voice.pos;
        let mut frac = voice.frac as u32;
        for slot in acc.iter_mut() {
            let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
            *slot = slot.wrapping_add(sample.wrapping_mul(vol));
            let total = frac.wrapping_add(voice.inc);
            frac = total as u16 as u32;
            let new_pos = pos.saturating_add((total >> 16) as usize);
            if new_pos >= pcm_len {
                match voice.handler {
                    EngineSwHandler::Loop => {
                        pos = Self::wrap_loop_pos(pcm_len, voice.loop_length as usize, new_pos);
                    }
                    EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                        voice.finished = true;
                    }
                }
            } else {
                pos = new_pos;
            }
        }
        voice.pos = pos;
        voice.frac = frac as u16;
    }

    /// Convert stereo accumulators to DMA bytes via the clamp LUT.
    pub fn clamp_stereo(
        acc_left: &[i32],
        acc_right: &[i32],
        out_left: &mut [i8],
        out_right: &mut [i8],
    ) {
        let len = acc_left
            .len()
            .min(acc_right.len())
            .min(out_left.len())
            .min(out_right.len());
        Self::clamp_mono(&acc_left[..len], &mut out_left[..len]);
        Self::clamp_mono(&acc_right[..len], &mut out_right[..len]);
    }

    /// Convert a mono accumulator to DMA bytes via the clamp LUT.
    pub fn clamp_mono(acc: &[i32], out: &mut [i8]) {
        let len = acc.len().min(out.len());
        for (&a, o) in acc[..len].iter().zip(out[..len].iter_mut()) {
            *o = clamp_acc_to_dma8(a);
        }
    }

    /// Silence all finished one-shot voices (the Thumb sequencer's job
    /// between mixer calls).
    #[cfg(feature = "alloc")]
    pub fn silence_finished_voices(&mut self) {
        for v in &mut self.voices {
            if v.finished {
                v.active = false;
                v.handler = EngineSwHandler::Silent;
            }
        }
    }
}

/// Number of fractional phases in the compile-time Lanczos-3 LUT (power of 2).
const LANCZOS3_PHASES: usize = 256;

/// 64-byte-aligned, power-of-2 padded Lanczos-3 polyphase LUT (8 KB, L1-resident).
///
/// Each 32-byte row stores the 6 normalized Lanczos-3 tap weights in lanes `0..6`
/// and `0.0` padding in lanes `6..8`, so indexing is a single bit-shift and no
/// row ever crosses a cache-line boundary.
#[repr(align(64))]
struct Lanczos3Lut([[f32; 8]; LANCZOS3_PHASES]);

/// Compile-time normalized 6-tap Lanczos-3 polyphase LUT (`256 * 8 * 4` = 8,192 bytes).
static LANCZOS3_LUT: Lanczos3Lut = build_lanczos3_lut();

/// Build the normalized, power-of-2 padded Lanczos-3 polyphase LUT at compile time.
const fn build_lanczos3_lut() -> Lanczos3Lut {
    let mut table = [[0.0f32; 8]; LANCZOS3_PHASES];
    let mut p = 0usize;
    while p < LANCZOS3_PHASES {
        let frac = (p as f64) / (LANCZOS3_PHASES as f64);
        let mut weights = [0.0f64; 6];
        let mut sum = 0.0f64;
        let mut idx = 0usize;
        while idx < 6 {
            let k = (idx as i32) - 2;
            let w = lanczos_kernel(frac - (k as f64), 3.0);
            weights[idx] = w;
            sum += w;
            idx += 1;
        }
        let inv = if sum > 1e-12 { 1.0 / sum } else { 0.0 };
        let mut j = 0usize;
        while j < 6 {
            table[p][j] = (weights[j] * inv) as f32;
            j += 1;
        }
        p += 1;
    }
    Lanczos3Lut(table)
}

/// Lanczos kernel `sinc(x) * sinc(x / a)` for `|x| < a`, else 0.
const fn lanczos_kernel(x: f64, a: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let ax = if x < 0.0 { -x } else { x };
    if ax >= a {
        return 0.0;
    }
    let pi_x = core::f64::consts::PI * x;
    let pi_x_a = pi_x / a;
    (sin_f64(pi_x) / pi_x) * (sin_f64(pi_x_a) / pi_x_a)
}

/// Sine via `[-pi/2, pi/2]` range reduction and a Taylor polynomial (`#![no_std]`).
const fn sin_f64(mut x: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let half_pi = core::f64::consts::FRAC_PI_2;
    let two_pi = 2.0 * pi;
    while x > pi {
        x -= two_pi;
    }
    while x < -pi {
        x += two_pi;
    }
    if x > half_pi {
        x = pi - x;
    } else if x < -half_pi {
        x = -pi - x;
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    // x^3/3!, x^5/5!, ... up to x^17/17! (< 1e-12 error on [-pi/2, pi/2]).
    let mut n = 1.0f64;
    let mut sign = -1.0f64;
    let mut i = 0;
    while i < 8 {
        term *= x2 / ((n + 1.0) * (n + 2.0));
        sum += sign * term;
        sign = -sign;
        n += 2.0;
        i += 1;
    }
    sum
}

/// Cosine helper.
const fn cos_f64(x: f64) -> f64 {
    sin_f64(x + core::f64::consts::FRAC_PI_2)
}

/// Floor for `f64` (`#![no_std]` compatible, truncates then adjusts).
#[inline]
const fn floor_f64(x: f64) -> f64 {
    let t = x as i64 as f64;
    if x < 0.0 && x != t {
        t - 1.0
    } else {
        t
    }
}

/// Compute square root of an `f64` (`#![no_std]` compatible).
#[inline]
#[must_use]
pub fn sqrt_f64(val: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        val.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if val < 0.0 {
            return f64::NAN;
        }
        if val == 0.0 || val.is_infinite() || val.is_nan() {
            return val;
        }
        let bits = val.to_bits();
        let mut x = f64::from_bits((bits >> 1) + (1023u64 << 51));
        if x <= 0.0 || x.is_nan() {
            x = val;
        }
        for _ in 0..6 {
            x = 0.5 * (x + val / x);
        }
        x
    }
}

/// High-fidelity 48,000 Hz `f32` renderer with Lanczos interpolation and
/// equal-power stereo panning.
#[derive(Debug, Clone, Copy)]
pub struct StudioSynth {
    /// Output sample rate in Hz (default 48,000).
    pub sample_rate: u32,
    /// Lanczos lobes (`a`); 3 uses the compile-time polyphase LUT.
    pub sinc_lobes: usize,
}

impl Default for StudioSynth {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl StudioSynth {
    /// Create a new `StudioSynth` at the given output rate.
    #[must_use]
    pub const fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            sinc_lobes: 3,
        }
    }

    /// Render one voice into stereo `f32` buffers (accumulating).
    ///
    /// `pos` is the source position in samples (advanced in place),
    /// `pitch_hz` is the playback frequency, `vol` is `0..=64`-style gain
    /// scaled to `0.0..=1.0` internally by `/64`, and `pan` is `-64..=64`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_voice_f32(
        &self,
        sample: &EngineSwSampleView<'_>,
        pos: &mut f64,
        pitch_hz: f64,
        vol: u8,
        pan: i8,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let len = out_left.len().min(out_right.len());
        if len == 0 || sample.pcm_i8.is_empty() || self.sample_rate == 0 {
            return;
        }
        let step = pitch_hz / (self.sample_rate as f64);
        // Fold the 1/128 i8-to-f32 normalization directly into channel gains.
        let scale = (vol as f64) / (64.0 * 128.0);
        // Equal-power pan: pan -64..=64 -> angle 0..=pi/2.
        let pan_norm = ((pan.clamp(-64, 64) as f64) + 64.0) / 128.0;
        let angle = pan_norm * core::f64::consts::FRAC_PI_2;
        let gain_l = (scale * cos_f64(angle)) as f32;
        let gain_r = (scale * sin_f64(angle)) as f32;
        let pcm = sample.pcm_i8;
        let looped =
            matches!(sample.loop_mode, EngineSwLoopMode::Forward) && sample.loop_length > 0;
        let loop_length = sample.loop_length as usize;

        if self.sinc_lobes == 3 {
            Self::render_lanczos3(
                pcm,
                pos,
                step,
                gain_l,
                gain_r,
                looped,
                loop_length,
                &mut out_left[..len],
                &mut out_right[..len],
            );
        } else {
            self.render_lanczos_general(
                pcm,
                pos,
                step,
                gain_l,
                gain_r,
                looped,
                loop_length,
                &mut out_left[..len],
                &mut out_right[..len],
            );
        }
    }

    /// Optimized Lanczos-3 renderer using Q32.32 interior-run chunking,
    /// the L1-resident padded polyphase LUT, and a balanced FMA tree.
    #[allow(clippy::too_many_arguments)]
    fn render_lanczos3(
        pcm: &[i8],
        pos: &mut f64,
        step: f64,
        gain_l: f32,
        gain_r: f32,
        looped: bool,
        loop_length: usize,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        const Q32_SCALE: f64 = 4_294_967_296.0;
        const Q32_INV: f64 = 1.0 / 4_294_967_296.0;

        let len = out_left.len();
        let pcm_len = pcm.len();
        let pcm_end = pcm_len as f64;
        let loop_len_f = loop_length as f64;
        let mut cur_pos = *pos;
        let mut off = 0usize;

        let can_interior = step > 0.0 && pcm_len >= 6 && step < 65_536.0;
        let step_fp = if can_interior {
            (step * Q32_SCALE) as u64
        } else {
            0
        };
        let min_interior_f = 2.0f64;
        let max_interior_f = pcm_len.saturating_sub(3) as f64;
        let min_fp = 2u64 << 32;
        let limit_fp = (pcm_len.saturating_sub(3) as u64) << 32;

        while off < len {
            if step_fp > 0 && cur_pos >= min_interior_f && cur_pos < max_interior_f {
                let mut fp = (cur_pos * Q32_SCALE) as u64;
                if fp >= min_fp && fp < limit_fp {
                    let safe = (((limit_fp - 1 - fp) / step_fp) as usize + 1).min(len - off);
                    let mut dl_chunks = out_left[off..off + safe].chunks_exact_mut(4);
                    let mut dr_chunks = out_right[off..off + safe].chunks_exact_mut(4);
                    for (l4, r4) in dl_chunks.by_ref().zip(dr_chunks.by_ref()) {
                        let mut vals = [0.0f32; 4];
                        for slot in &mut vals {
                            let base = (fp >> 32) as usize;
                            let phase = ((fp >> 24) & 0xFF) as usize;
                            let w = &LANCZOS3_LUT.0[phase];
                            let s = &pcm[base - 2..base + 4];
                            let p0 = (s[0] as f32) * w[0] + (s[1] as f32) * w[1];
                            let p1 = (s[2] as f32) * w[2] + (s[3] as f32) * w[3];
                            let p2 = (s[4] as f32) * w[4] + (s[5] as f32) * w[5];
                            *slot = (p0 + p1) + p2;
                            fp = fp.wrapping_add(step_fp);
                        }
                        l4[0] += vals[0] * gain_l;
                        l4[1] += vals[1] * gain_l;
                        l4[2] += vals[2] * gain_l;
                        l4[3] += vals[3] * gain_l;
                        r4[0] += vals[0] * gain_r;
                        r4[1] += vals[1] * gain_r;
                        r4[2] += vals[2] * gain_r;
                        r4[3] += vals[3] * gain_r;
                    }
                    let dl_rem = dl_chunks.into_remainder();
                    let dr_rem = dr_chunks.into_remainder();
                    for (l, r) in dl_rem.iter_mut().zip(dr_rem.iter_mut()) {
                        let base = (fp >> 32) as usize;
                        let phase = ((fp >> 24) & 0xFF) as usize;
                        let w = &LANCZOS3_LUT.0[phase];
                        let s = &pcm[base - 2..base + 4];
                        let p0 = (s[0] as f32) * w[0] + (s[1] as f32) * w[1];
                        let p1 = (s[2] as f32) * w[2] + (s[3] as f32) * w[3];
                        let p2 = (s[4] as f32) * w[4] + (s[5] as f32) * w[5];
                        let value = (p0 + p1) + p2;
                        *l += value * gain_l;
                        *r += value * gain_r;
                        fp = fp.wrapping_add(step_fp);
                    }
                    cur_pos = (fp as f64) * Q32_INV;
                    off += safe;
                    continue;
                }
            }

            // Boundary frame (start/end of sample, loop seam, or non-positive step).
            let value = Self::sample_lanczos3_boundary(pcm, cur_pos, looped, loop_length);
            out_left[off] += value * gain_l;
            out_right[off] += value * gain_r;
            cur_pos += step;
            off += 1;

            if looped {
                if cur_pos >= pcm_end {
                    cur_pos -= loop_len_f;
                    if cur_pos >= pcm_end {
                        cur_pos = pcm_end - 1.0;
                    }
                }
            } else if cur_pos >= pcm_end {
                cur_pos = pcm_end;
                // All taps at `base = pcm_len` are `pcm_len - 2..=pcm_len + 3`;
                // once `cur_pos >= pcm_end`, remaining frames are strictly past the
                // sample end unless the 2-tap tail still overlaps `pcm_len - 2..pcm_len`.
            }
        }

        *pos = cur_pos;
    }

    /// Fetch one unscaled interpolated sample at a boundary via the Lanczos-3 LUT.
    #[inline]
    fn sample_lanczos3_boundary(pcm: &[i8], pos: f64, looped: bool, loop_length: usize) -> f32 {
        let base_f = floor_f64(pos);
        let frac = pos - base_f;
        let phase = ((frac * (LANCZOS3_PHASES as f64)) as usize).min(LANCZOS3_PHASES - 1);
        let w = &LANCZOS3_LUT.0[phase];
        let base = base_f as i64;
        let s0 = Self::fetch(pcm, base - 2, looped, loop_length) as f32;
        let s1 = Self::fetch(pcm, base - 1, looped, loop_length) as f32;
        let s2 = Self::fetch(pcm, base, looped, loop_length) as f32;
        let s3 = Self::fetch(pcm, base + 1, looped, loop_length) as f32;
        let s4 = Self::fetch(pcm, base + 2, looped, loop_length) as f32;
        let s5 = Self::fetch(pcm, base + 3, looped, loop_length) as f32;
        let p0 = s0 * w[0] + s1 * w[1];
        let p1 = s2 * w[2] + s3 * w[3];
        let p2 = s4 * w[4] + s5 * w[5];
        (p0 + p1) + p2
    }

    /// Render one voice via the general Lanczos-`a` kernel (`sinc_lobes != 3`).
    #[allow(clippy::too_many_arguments)]
    fn render_lanczos_general(
        &self,
        pcm: &[i8],
        pos: &mut f64,
        step: f64,
        gain_l: f32,
        gain_r: f32,
        looped: bool,
        loop_length: usize,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let a = self.sinc_lobes.max(1) as i64;
        let a_f = a as f64;
        let pcm_end = pcm.len() as f64;
        let loop_len_f = loop_length as f64;
        let mut cur_pos = *pos;

        for (l, r) in out_left.iter_mut().zip(out_right.iter_mut()) {
            let base = floor_f64(cur_pos) as i64;
            let mut acc = 0.0f64;
            let mut sum = 0.0f64;
            let mut tap = -a;
            while tap <= a {
                let idx = base + tap;
                let w = lanczos_kernel(cur_pos - (idx as f64), a_f);
                acc += (Self::fetch(pcm, idx, looped, loop_length) as f64) * w;
                sum += w;
                tap += 1;
            }
            let value = if sum.abs() < 1e-12 {
                0.0
            } else {
                (acc / sum) as f32
            };
            *l += value * gain_l;
            *r += value * gain_r;
            cur_pos += step;
            if looped {
                if cur_pos >= pcm_end {
                    cur_pos -= loop_len_f;
                    if cur_pos >= pcm_end {
                        cur_pos = pcm_end - 1.0;
                    }
                }
            } else if cur_pos >= pcm_end {
                cur_pos = pcm_end;
            }
        }
        *pos = cur_pos;
    }

    /// Fetch a PCM sample by index with loop/clamp boundary handling.
    #[inline]
    fn fetch(pcm: &[i8], idx: i64, looped: bool, loop_length: usize) -> i8 {
        if looped && loop_length > 0 {
            let len = pcm.len() as i64;
            let ll = loop_length as i64;
            let mut i = idx;
            if i >= len {
                i -= ll;
                if i >= len {
                    i = len - 1;
                }
            }
            if i < 0 {
                i = 0;
            }
            pcm[i as usize]
        } else if idx < 0 || idx as usize >= pcm.len() {
            0
        } else {
            pcm[idx as usize]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::EngineSwSampleView;

    #[test]
    fn test_clamp_lut_exact() {
        assert_eq!(clamp_acc_to_dma8(0), 0);
        assert_eq!(clamp_acc_to_dma8(64), 0); // (64>>6)=1, 1>>1=0
        assert_eq!(clamp_acc_to_dma8(128), 1);
        assert_eq!(clamp_acc_to_dma8(-128), -1);
        assert_eq!(clamp_acc_to_dma8(16384), 127);
        assert_eq!(clamp_acc_to_dma8(-16384), -128);
        assert_eq!(clamp_acc_to_dma8(256 * 64), 127); // sample 64 * vol 256
    }

    #[test]
    fn test_studio_center_pan() {
        let pcm: [i8; 8] = [0, 64, 127, 64, 0, -64, -127, -64];
        let sample = EngineSwSampleView::from_signed_pcm(0, 8000, &pcm);
        let studio = StudioSynth::new(48_000);
        let mut pos = 0.0f64;
        let mut l = [0.0f32; 16];
        let mut r = [0.0f32; 16];
        studio.render_voice_f32(&sample, &mut pos, 8000.0, 64, 0, &mut l, &mut r);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!((a - b).abs() < 1e-5, "center pan gains differ: {a} vs {b}");
        }
        assert!(l.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn test_studio_hard_pan_exact_zero() {
        let pcm: [i8; 16] = [0, 32, 64, 96, 127, 96, 64, 32, 0, -32, -64, -96, -127, -96, -64, -32];
        let sample = EngineSwSampleView::from_signed_pcm(0, 8000, &pcm);
        let studio = StudioSynth::new(48_000);
        let mut pos = 2.0f64;
        let mut l = [0.0f32; 16];
        let mut r = [0.0f32; 16];
        studio.render_voice_f32(&sample, &mut pos, 8000.0, 64, 64, &mut l, &mut r);
        assert!(l.iter().all(|&x| x.abs() < 1e-7));
        assert!(r.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn test_silent_handler_is_silent() {
        let pcm: [i8; 8] = [100; 8];
        let mut voice = EngineSwVoice::new();
        voice.active = true;
        voice.vol_left = 256;
        voice.vol_right = 256;
        let mut acc_l = [0i32; 8];
        let mut acc_r = [0i32; 8];
        AccuracySynth::mix_voice_stereo(&pcm, &mut voice, &mut acc_l, &mut acc_r);
        assert_eq!(acc_l, [0; 8]);
        assert_eq!(acc_r, [0; 8]);
        AccuracySynth::mix_voice_mono(&pcm, &mut voice, &mut acc_l);
        assert_eq!(acc_l, [0; 8]);
    }
}
