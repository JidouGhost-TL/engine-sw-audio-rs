//! EIRE hardware timer, pitch, and fixed-point phase math.
//!
//! The EIRE driver clocks DirectSound FIFO DMA from Timer 0. The timer
//! reload is configured per title so that one mixer call fills exactly one
//! 60 Hz frame of samples; observed retail configurations include
//! 10,512 Hz, 21,024 Hz, and 31,536 Hz. The ARM mixer itself is
//! rate-independent: it mixes a caller-supplied number of frames using a
//! 16-bit fractional phase accumulator and a 32-bit phase increment.

/// GBA master CPU clock frequency in Hz (`2^24`).
pub const GBA_CLOCK_HZ: u32 = 16_777_216;

/// Most common EIRE mixing rate in Hz (Timer 0 reload `64738`, 798 ticks).
pub const ENGINE_SW_MIX_RATE: u32 = 21_024;

/// Timer 0 reload value producing [`ENGINE_SW_MIX_RATE`] at prescaler 1.
pub const ENGINE_SW_TIMER0_RELOAD: u16 = 64_738;

/// Convert a GBA Timer 0 reload value (prescaler 1) to a sample rate in Hz.
#[inline]
#[must_use]
pub const fn rate_from_timer_reload(reload: u16) -> u32 {
    let cycles = 65_536u32.saturating_sub(reload as u32);
    if cycles == 0 {
        return 0;
    }
    (GBA_CLOCK_HZ + cycles / 2) / cycles
}

/// Convert a playback frequency in Hz to a Q16.16 phase increment at `output_rate`.
///
/// Matches the ARM mixer phase update `frac += inc; pos += frac >> 16`,
/// where an increment of `0x0001_0000` advances exactly one sample per frame.
#[inline]
#[must_use]
pub const fn freq_to_inc_q16(freq_hz: u32, output_rate: u32) -> u32 {
    if output_rate == 0 {
        return 0;
    }
    (((freq_hz as u64) << 16) / (output_rate as u64)) as u32
}

/// Convert a Q16.16 phase increment back to Hz at the given output rate.
#[inline]
#[must_use]
pub const fn inc_q16_to_freq(inc_q16: u32, output_rate: u32) -> u32 {
    (((inc_q16 as u64) * (output_rate as u64)) >> 16) as u32
}

/// Compute the ARM pitch increment from a frequency-table entry and a master
/// tuning word, matching the Thumb calculator (`table * master >> 8`,
/// stored to voice `+0x44`).
#[inline]
#[must_use]
pub const fn compute_pitch_inc(table_entry: u32, master: u32) -> u32 {
    ((table_entry as u64 * master as u64) >> 8) as u32
}

/// Clamp an EIRE pan value to the ARM range `-64..=64`.
#[inline]
#[must_use]
pub const fn clamp_pan(pan: i32) -> i32 {
    if pan < -64 {
        -64
    } else if pan > 64 {
        64
    } else {
        pan
    }
}

/// Compute exact EIRE stereo voice volumes `(vol_left, vol_right)`.
///
/// Matches the Thumb pitch/volume calculator: with a master volume word,
/// each side is `((64 -/+ pan) * vol * env_vol * (master >> 4)) >> 24`;
/// without it, each side is `((64 -/+ pan) * vol * env_vol) >> 12`.
/// Here `vol` is the vibrato-adjusted channel volume and `env_vol` is the
/// envelope level (`voice +0x22`).
#[inline]
#[must_use]
pub const fn stereo_volumes(vol: i32, env_vol: i32, pan: i8, master: Option<i32>) -> (i32, i32) {
    let p = clamp_pan(pan as i32) as i64;
    let left_scale = 64 - p;
    let right_scale = 64 + p;
    let v = vol as i64;
    let e = env_vol as i64;
    match master {
        Some(m) => {
            let scaled = (m >> 4) as i64;
            let left = ((left_scale * v * e * scaled) >> 24) as i32;
            let right = ((right_scale * v * e * scaled) >> 24) as i32;
            (left, right)
        }
        None => {
            let left = ((left_scale * v * e) >> 12) as i32;
            let right = ((right_scale * v * e) >> 12) as i32;
            (left, right)
        }
    }
}

/// Compute the exact EIRE mono voice volume.
///
/// With a master volume word the result is `(vol * env_vol * master) >> 22`;
/// without it, `(vol * env_vol) >> 6`.
#[inline]
#[must_use]
pub const fn mono_volume(vol: i32, env_vol: i32, master: Option<i32>) -> i32 {
    let v = vol as i64;
    let e = env_vol as i64;
    match master {
        Some(m) => ((v * e * (m as i64)) >> 22) as i32,
        None => ((v * e) >> 6) as i32,
    }
}

/// 12-tone equal-temperament semitone multipliers in Q16.16 fixed-point.
const SEMITONE_Q16: [u32; 12] = [
    65_536, 69_433, 73_562, 77_936, 82_570, 87_480, 92_682, 98_193, 104_032, 110_218, 116_772,
    123_715,
];

/// Compute a playback frequency in Hz for a base rate shifted by semitones.
#[inline]
#[must_use]
pub const fn note_to_freq_hz(base_freq: u32, semitone_offset: i32) -> u32 {
    if base_freq == 0 {
        return 0;
    }
    let octave = semitone_offset.div_euclid(12);
    let semi = semitone_offset.rem_euclid(12) as usize;
    let scaled = ((base_freq as u64 * SEMITONE_Q16[semi] as u64) + 32_768) >> 16;
    if octave >= 0 {
        let shift = if octave > 16 { 16 } else { octave as u32 };
        let val = scaled << shift;
        if val > u32::MAX as u64 {
            u32::MAX
        } else {
            val as u32
        }
    } else {
        let shift = if -octave > 31 { 31 } else { (-octave) as u32 };
        (scaled >> shift) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_timer_and_inc() {
        assert_eq!(rate_from_timer_reload(ENGINE_SW_TIMER0_RELOAD), 21_024);
        assert_eq!(rate_from_timer_reload(65_004), 31_536);
        assert_eq!(rate_from_timer_reload(63_940), 10_512);
        assert_eq!(freq_to_inc_q16(21_024, 21_024), 0x0001_0000);
        assert_eq!(freq_to_inc_q16(10_512, 21_024), 0x0000_8000);
        assert_eq!(inc_q16_to_freq(0x0001_0000, 21_024), 21_024);
    }

    #[test]
    fn test_volumes_exact_thumb() {
        // No master: (64 * 16 * 16) >> 12 = 4 per side at center pan.
        assert_eq!(stereo_volumes(16, 16, 0, None), (4, 4));
        // Hard left: left (128 * 16 * 16) >> 12 = 8, right 0.
        assert_eq!(stereo_volumes(16, 16, -64, None), (8, 0));
        assert_eq!(stereo_volumes(16, 16, 64, None), (0, 8));
        // Mono without master: (16 * 16) >> 6 = 4.
        assert_eq!(mono_volume(16, 16, None), 4);
        // Pitch: table * master >> 8.
        assert_eq!(compute_pitch_inc(0x1_0000, 0x100), 0x1_0000);
    }

    #[test]
    fn test_note_to_freq() {
        assert_eq!(note_to_freq_hz(8_363, 0), 8_363);
        assert_eq!(note_to_freq_hz(8_363, 12), 16_726);
    }
}
