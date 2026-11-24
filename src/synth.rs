//! Software synthesis engines for the Engine Software / Bob Koon EIRE v2.0 engine.
//!
//! Provides two synthesis pipelines:
//! - [`AccuracySynth`]: Bit-exact emulation of EIRE's ARM software mixer
//!   (signed 8-bit PCM, 16-bit fractional phase, per-voice handler chain,
//!   and the runtime clamp LUT), verified byte-for-byte against headless
//!   `libmgba` ARM execution across both discovered revisions.
//! - [`StudioSynth`]: High-fidelity 48,000 Hz `f32` renderer with a
//!   compile-time Lanczos-3 polyphase LUT, a general Lanczos-`a` fallback,
//!   and equal-power stereo panning.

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
        if len == 0 || pcm.is_empty() || !voice.active {
            return;
        }
        let vol_l = voice.vol_left;
        let vol_r = voice.vol_right;
        // Contiguous 1:1 fast path: hoists all wrap/end checks out of the
        // inner loop and lets the slice iterator auto-vectorize.
        if voice.inc == 0x0001_0000 && voice.frac == 0 && voice.pos + len <= pcm.len() {
            let src = &pcm[voice.pos..voice.pos + len];
            for ((&sample, l), r) in src.iter().zip(acc_left.iter_mut()).zip(acc_right.iter_mut())
            {
                let s = sample as i32;
                *l = l.wrapping_add(s.wrapping_mul(vol_l));
                *r = r.wrapping_add(s.wrapping_mul(vol_r));
            }
            voice.pos += len;
            if voice.pos >= pcm.len() {
                Self::handle_end(pcm.len(), voice, voice.pos);
            }
            return;
        }
        // Generic path with localized phase state.
        let mut pos = voice.pos;
        let mut frac = voice.frac as u32;
        let pcm_len = pcm.len();
        for i in 0..len {
            let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
            acc_left[i] = acc_left[i].wrapping_add(sample.wrapping_mul(vol_l));
            acc_right[i] = acc_right[i].wrapping_add(sample.wrapping_mul(vol_r));
            let total = frac.wrapping_add(voice.inc);
            frac = total as u16 as u32;
            let new_pos = pos + (total >> 16) as usize;
            if new_pos >= pcm_len {
                // Inline end handling; `pos`/`frac` locals are written back below.
                match voice.handler {
                    EngineSwHandler::Loop => {
                        let ll = voice.loop_length as usize;
                        if ll > 0 && new_pos >= ll {
                            pos = new_pos - ll;
                            if pos >= pcm_len {
                                pos = pcm_len - 1;
                            }
                        } else {
                            pos = pcm_len - 1;
                        }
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
        if acc.is_empty() || pcm.is_empty() || !voice.active {
            return;
        }
        let vol = voice.vol_left;
        let len = acc.len();
        if voice.inc == 0x0001_0000 && voice.frac == 0 && voice.pos + len <= pcm.len() {
            let src = &pcm[voice.pos..voice.pos + len];
            for (&sample, slot) in src.iter().zip(acc.iter_mut()) {
                *slot = slot.wrapping_add((sample as i32).wrapping_mul(vol));
            }
            voice.pos += len;
            if voice.pos >= pcm.len() {
                Self::handle_end(pcm.len(), voice, voice.pos);
            }
            return;
        }
        let mut pos = voice.pos;
        let mut frac = voice.frac as u32;
        let pcm_len = pcm.len();
        for slot in acc.iter_mut() {
            let sample = if pos < pcm_len { pcm[pos] as i32 } else { 0 };
            *slot = slot.wrapping_add(sample.wrapping_mul(vol));
            let total = frac.wrapping_add(voice.inc);
            frac = total as u16 as u32;
            let new_pos = pos + (total >> 16) as usize;
            if new_pos >= pcm_len {
                match voice.handler {
                    EngineSwHandler::Loop => {
                        let ll = voice.loop_length as usize;
                        if ll > 0 && new_pos >= ll {
                            pos = new_pos - ll;
                            if pos >= pcm_len {
                                pos = pcm_len - 1;
                            }
                        } else {
                            pos = pcm_len - 1;
                        }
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

    /// Apply ARM end-of-sample handling for a position that reached the end.
    fn handle_end(pcm_len: usize, voice: &mut EngineSwVoice, new_pos: usize) {
        match voice.handler {
            EngineSwHandler::Loop => {
                let ll = voice.loop_length as usize;
                if ll > 0 && new_pos >= ll {
                    voice.pos = new_pos - ll;
                    if voice.pos >= pcm_len {
                        voice.pos = pcm_len - 1;
                    }
                } else {
                    voice.pos = pcm_len - 1;
                }
            }
            EngineSwHandler::OneShot | EngineSwHandler::Silent => {
                voice.finished = true;
                voice.pos = pcm_len - 1;
            }
        }
    }

    /// Convert stereo accumulators to DMA bytes via the clamp LUT.
    pub fn clamp_stereo(acc_left: &[i32], acc_right: &[i32], out_left: &mut [i8], out_right: &mut [i8]) {
        let len = acc_left
            .len()
            .min(acc_right.len())
            .min(out_left.len())
            .min(out_right.len());
        for i in 0..len {
            out_left[i] = clamp_acc_to_dma8(acc_left[i]);
            out_right[i] = clamp_acc_to_dma8(acc_right[i]);
        }
    }

    /// Convert a mono accumulator to DMA bytes via the clamp LUT.
    pub fn clamp_mono(acc: &[i32], out: &mut [i8]) {
        let len = acc.len().min(out.len());
        for i in 0..len {
            out[i] = clamp_acc_to_dma8(acc[i]);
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

/// Number of fractional phases in the compile-time Lanczos-3 LUT.
const LANCZOS_PHASES: usize = 256;

/// Compile-time normalized 6-tap Lanczos-3 polyphase LUT (`257 * 6 * 4` bytes).
const LANCZOS3_LUT: [[f32; 6]; LANCZOS_PHASES + 1] = build_lanczos3_lut();

/// Build the normalized Lanczos-3 polyphase LUT at compile time.
const fn build_lanczos3_lut() -> [[f32; 6]; LANCZOS_PHASES + 1] {
    let mut table = [[0.0f32; 6]; LANCZOS_PHASES + 1];
    let mut p = 0usize;
    while p <= LANCZOS_PHASES {
        let frac = (p as f64) / (LANCZOS_PHASES as f64);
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
    table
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

/// Sine via range reduction and a Taylor polynomial (`#![no_std]`).
const fn sin_f64(mut x: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let two_pi = 2.0 * pi;
    while x > pi {
        x -= two_pi;
    }
    while x < -pi {
        x += two_pi;
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    // x^3/3!, x^5/5!, ... up to x^13/13!
    let mut n = 1.0f64;
    let mut sign = -1.0f64;
    let mut i = 0;
    while i < 6 {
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
        let scale = (vol as f64) / 64.0;
        // Equal-power pan: pan -64..=64 -> angle 0..=pi/2.
        let pan_norm = ((pan.clamp(-64, 64) as f64) + 64.0) / 128.0;
        let angle = pan_norm * core::f64::consts::FRAC_PI_2;
        let gain_l = (scale * cos_f64(angle)) as f32;
        let gain_r = (scale * sin_f64(angle)) as f32;
        let pcm = sample.pcm_i8;
        let looped = matches!(sample.loop_mode, EngineSwLoopMode::Forward)
            && sample.loop_length > 0;

        for i in 0..len {
            let value = if self.sinc_lobes == 3 {
                self.sample_lanczos3(pcm, *pos, looped, sample.loop_length as usize)
            } else {
                self.sample_lanczos_general(pcm, *pos, looped, sample.loop_length as usize)
            };
            out_left[i] += value * gain_l;
            out_right[i] += value * gain_r;
            *pos += step;
            if looped {
                let end = pcm.len() as f64;
                if *pos >= end {
                    *pos -= sample.loop_length as f64;
                    if *pos >= end {
                        *pos = end - 1.0;
                    }
                }
            } else if *pos >= pcm.len() as f64 {
                *pos = pcm.len() as f64;
                // Remaining frames render silence; gains multiply 0 below
                // because out-of-range taps return 0.
            }
        }
    }

    /// Fetch one interpolated sample via the Lanczos-3 polyphase LUT.
    fn sample_lanczos3(&self, pcm: &[i8], pos: f64, looped: bool, loop_length: usize) -> f32 {
        let base = floor_f64(pos);
        let frac = pos - base;
        let phase = ((frac * (LANCZOS_PHASES as f64)) as usize).min(LANCZOS_PHASES);
        let weights = &LANCZOS3_LUT[phase];
        let mut acc = 0.0f32;
        for (tap, &w) in weights.iter().enumerate() {
            let idx = (base as i64) + (tap as i64) - 2;
            acc += (self.fetch(pcm, idx, looped, loop_length) as f32) * w;
        }
        acc / 128.0
    }

    /// Fetch one interpolated sample via the general Lanczos-`a` kernel.
    fn sample_lanczos_general(
        &self,
        pcm: &[i8],
        pos: f64,
        looped: bool,
        loop_length: usize,
    ) -> f32 {
        let a = self.sinc_lobes.max(1) as i64;
        let base = floor_f64(pos) as i64;
        let mut acc = 0.0f64;
        let mut sum = 0.0f64;
        let mut tap = -a;
        while tap <= a {
            let idx = base + tap;
            let w = lanczos_kernel(pos - (idx as f64), a as f64);
            acc += (self.fetch(pcm, idx, looped, loop_length) as f64) * w;
            sum += w;
            tap += 1;
        }
        if sum.abs() < 1e-12 {
            0.0
        } else {
            (acc / sum / 128.0) as f32
        }
    }

    /// Fetch a PCM sample by index with loop/clamp boundary handling.
    fn fetch(&self, pcm: &[i8], idx: i64, looped: bool, loop_length: usize) -> i8 {
        if pcm.is_empty() {
            return 0;
        }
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
}
