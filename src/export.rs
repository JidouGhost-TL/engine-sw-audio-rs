//! Hardened, single-buffer 16-bit PCM WAV encoder and SoundFont 2.04 (`.sf2`)
//! builder for EIRE audio banks (requires `alloc`).

use alloc::vec;
use alloc::vec::Vec;

use crate::bank::{EireRom, MusicSample, SfxSample};
use crate::error::{Error, Result};
use crate::{BASE_SAMPLE_RATE_HZ, ROOT_KEY};

/// Maximum single sample payload accepted for WAV or SF2 export (2 MiB).
pub const MAX_SAMPLE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum aggregate deduplicated PCM bytes accepted for a single SF2 bank (32 MiB).
pub const MAX_TOTAL_PCM_BYTES: usize = 32 * 1024 * 1024;

/// Maximum accepted WAV/SF2 playback sample rate in Hz.
pub const MAX_WAV_SAMPLE_RATE: u32 = 192_000;

/// Maximum byte length of the SoundFont 2.04 `INAM` string (excluding NUL terminator).
const MAX_INAM_BYTES: usize = 255;

/// SoundFont 2.04 requires 46 zero samples of padding after each sample in `smpl`.
const SF2_PAD_SAMPLES: usize = 46;

/// Encodes signed 8-bit mono PCM bytes as a 16-bit signed mono RIFF WAVE file.
///
/// Uses a single allocation and SIMD-friendly `chunks_exact_mut(2)` expansion.
/// Validates `sample_rate` in `1..=MAX_WAV_SAMPLE_RATE`, enforces [`MAX_SAMPLE_BYTES`],
/// and rejects container size overflow with [`Error::SizeOverflow`].
pub fn export_wav(pcm: &[u8], sample_rate: u32) -> Result<Vec<u8>> {
    if sample_rate == 0 || sample_rate > MAX_WAV_SAMPLE_RATE {
        return Err(Error::InvalidSampleRate(sample_rate));
    }
    if pcm.len() > MAX_SAMPLE_BYTES {
        return Err(Error::LimitExceeded("WAV sample exceeds MAX_SAMPLE_BYTES"));
    }

    let data_bytes = pcm.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
    let data_bytes_u32 = u32::try_from(data_bytes).map_err(|_| Error::SizeOverflow)?;
    let riff_size = 36u32
        .checked_add(data_bytes_u32)
        .ok_or(Error::SizeOverflow)?;
    let total_len = 44usize.checked_add(data_bytes).ok_or(Error::SizeOverflow)?;
    let byte_rate = sample_rate.checked_mul(2).ok_or(Error::SizeOverflow)?;

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");

    // fmt chunk (PCM, mono, 16-bit)
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&1u16.to_le_bytes());
    out[22..24].copy_from_slice(&1u16.to_le_bytes());
    out[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    out[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    out[32..34].copy_from_slice(&2u16.to_le_bytes());
    out[34..36].copy_from_slice(&16u16.to_le_bytes());

    // data chunk
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&data_bytes_u32.to_le_bytes());

    // Expand signed 8-bit PCM to 16-bit LE (`(b as i8 as i16) << 8` == `[0, b]`).
    for (dst, &b) in out[44..].chunks_exact_mut(2).zip(pcm.iter()) {
        dst[0] = 0;
        dst[1] = b;
    }

    Ok(out)
}

/// Encodes a [`MusicSample`] as a 16-bit mono WAV at the engine's native XM C-4 rate (`8,363 Hz`).
pub fn export_music_sample_wav(sample: &MusicSample<'_>) -> Result<Vec<u8>> {
    export_wav(sample.pcm, BASE_SAMPLE_RATE_HZ)
}

/// Encodes an [`SfxSample`] as a 16-bit mono WAV at its header's native sample rate.
pub fn export_sfx_sample_wav(sample: &SfxSample<'_>) -> Result<Vec<u8>> {
    export_wav(sample.pcm, sample.entry.sample_rate)
}

struct UniquePcmSpan<'a> {
    rom_offset: usize,
    smpl_start: u32,
    pcm: &'a [u8],
}

struct ShdrEntry {
    is_sfx: bool,
    bank_idx: u16,
    prog_idx: u16,
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    sample_rate: u32,
    root_key: u8,
    pitch_corr: i8,
    looped: bool,
}

/// Builds a SoundFont 2.04 (`.sf2`) bank containing all music samples and SFX samples in `rom`.
///
/// - Deduplicates identical `(rom_offset, len)` sample spans so shared PCM is stored once.
/// - Enforces [`MAX_SAMPLE_BYTES`] per sample and [`MAX_TOTAL_PCM_BYTES`] (32 MiB) aggregate.
/// - Writes the entire RIFF `sfbk` container in a single pre-sized allocation with
///   SIMD-friendly `chunks_exact_mut(2)` PCM expansion and strict checked size arithmetic.
/// - Music bank `b` samples are placed in GM bank `b + idx / 128`, program `idx % 128`,
///   at `8,363 Hz` with root key adjusted by `relative_note`, pitch correction from `finetune`,
///   and loop points preserved when `loop_len != 0`.
/// - SFX bank `s` samples are placed in GM bank `64 + s + idx / 128`, program `idx % 128`,
///   at each entry's native `sample_rate`.
pub fn build_sf2(rom: &EireRom<'_>, bank_name: &str) -> Result<Vec<u8>> {
    let mut unique_spans: Vec<UniquePcmSpan<'_>> = Vec::new();
    let mut entries: Vec<ShdrEntry> = Vec::new();
    let mut total_pcm_bytes: usize = 0;
    let mut cursor_samples: u32 = 0;
    let mut looped_count: usize = 0;

    // 1a. Collect all music bank samples via O(S) iterator.
    for b_idx in 0..rom.music_bank_count() {
        let Some(iter) = rom.music_samples(b_idx) else {
            continue;
        };
        for sample in iter {
            if sample.pcm.is_empty() {
                continue;
            }
            if sample.pcm.len() > MAX_SAMPLE_BYTES {
                return Err(Error::LimitExceeded(
                    "SF2 music sample exceeds MAX_SAMPLE_BYTES",
                ));
            }
            let len_u32 = u32::try_from(sample.pcm.len()).map_err(|_| Error::SizeOverflow)?;
            let start = intern_pcm_span(
                &mut unique_spans,
                &mut total_pcm_bytes,
                &mut cursor_samples,
                sample.pcm_offset,
                sample.pcm,
                len_u32,
            )?;
            let end = start.checked_add(len_u32).ok_or(Error::SizeOverflow)?;
            let (loop_start, loop_end, looped) = if sample.header.is_looped() {
                let ls = start
                    .checked_add(sample.header.loop_start)
                    .ok_or(Error::SizeOverflow)?;
                let le = ls
                    .checked_add(sample.header.loop_len)
                    .ok_or(Error::SizeOverflow)?
                    .min(end);
                (ls, le, le > ls)
            } else {
                (start, end, false)
            };
            if looped {
                looped_count = looped_count.checked_add(1).ok_or(Error::SizeOverflow)?;
            }

            let rk = (i16::from(ROOT_KEY) - i16::from(sample.header.relative_note)).clamp(0, 127)
                as u8;
            let corr = ((i32::from(sample.header.finetune) * 100) / 128).clamp(-100, 100) as i8;
            let s_idx = usize::from(sample.index);
            let bank_num = u16::try_from(b_idx)
                .map_err(|_| Error::SizeOverflow)?
                .checked_add(u16::try_from(s_idx / 128).map_err(|_| Error::SizeOverflow)?)
                .ok_or(Error::SizeOverflow)?;
            let prog_num = u16::try_from(s_idx % 128).map_err(|_| Error::SizeOverflow)?;

            entries.push(ShdrEntry {
                is_sfx: false,
                bank_idx: bank_num,
                prog_idx: prog_num,
                start,
                end,
                loop_start,
                loop_end,
                sample_rate: BASE_SAMPLE_RATE_HZ,
                root_key: rk,
                pitch_corr: corr,
                looped,
            });
        }
    }

    // 1b. Collect all SFX bank samples.
    for b_idx in 0..rom.sfx_bank_count() {
        let Some(bank) = rom.sfx_bank(b_idx) else {
            continue;
        };
        for s_idx in 0..bank.sample_count {
            let Some(sample) = rom.sfx_sample(b_idx, s_idx) else {
                continue;
            };
            if sample.pcm.is_empty() {
                continue;
            }
            if sample.pcm.len() > MAX_SAMPLE_BYTES {
                return Err(Error::LimitExceeded(
                    "SF2 SFX sample exceeds MAX_SAMPLE_BYTES",
                ));
            }
            if sample.entry.sample_rate == 0 || sample.entry.sample_rate > MAX_WAV_SAMPLE_RATE {
                return Err(Error::InvalidSampleRate(sample.entry.sample_rate));
            }
            let len_u32 = u32::try_from(sample.pcm.len()).map_err(|_| Error::SizeOverflow)?;
            let start = intern_pcm_span(
                &mut unique_spans,
                &mut total_pcm_bytes,
                &mut cursor_samples,
                sample.pcm_offset,
                sample.pcm,
                len_u32,
            )?;
            let end = start.checked_add(len_u32).ok_or(Error::SizeOverflow)?;

            let bank_num = 64u16
                .checked_add(u16::try_from(b_idx).map_err(|_| Error::SizeOverflow)?)
                .and_then(|v| v.checked_add(u16::try_from(s_idx / 128).ok()?))
                .ok_or(Error::SizeOverflow)?;
            let prog_num = u16::try_from(s_idx % 128).map_err(|_| Error::SizeOverflow)?;

            entries.push(ShdrEntry {
                is_sfx: true,
                bank_idx: bank_num,
                prog_idx: prog_num,
                start,
                end,
                loop_start: start,
                loop_end: end,
                sample_rate: sample.entry.sample_rate,
                root_key: ROOT_KEY,
                pitch_corr: 0,
                looped: false,
            });
        }
    }

    if entries.is_empty() {
        return Err(Error::EmptyBank);
    }

    // Validate SF2 u16 table index limits (must fit terminal EOP/EOI/EOS record).
    let count = entries.len();
    if count >= usize::from(u16::MAX) {
        return Err(Error::SizeOverflow);
    }
    let count_u16 = u16::try_from(count).map_err(|_| Error::SizeOverflow)?;
    let total_igen_records = count
        .checked_add(looped_count)
        .ok_or(Error::SizeOverflow)?;
    if total_igen_records >= usize::from(u16::MAX) {
        return Err(Error::SizeOverflow);
    }

    // 2. Pre-compute exact chunk and LIST sizes (all even-aligned per SF2 2.04 spec).
    let name_str = if bank_name.is_empty() {
        "EIRE"
    } else {
        truncate_utf8(bank_name, MAX_INAM_BYTES)
    };
    let isng_payload_len = zstr_even_len("EMU8000")?;
    let inam_payload_len = zstr_even_len(name_str)?;

    // INFO LIST body = ifil(8+4) + isng(8+isng_len) + INAM(8+inam_len)
    let info_body_len = 12usize
        .checked_add(8)
        .and_then(|v| v.checked_add(isng_payload_len))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(inam_payload_len))
        .ok_or(Error::SizeOverflow)?;
    let info_list_size = u32::try_from(4usize.checked_add(info_body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;

    // sdta LIST body = smpl(8 + cursor_samples * 2)
    let smpl_bytes = (cursor_samples as usize)
        .checked_mul(2)
        .ok_or(Error::SizeOverflow)?;
    let smpl_bytes_u32 = u32::try_from(smpl_bytes).map_err(|_| Error::SizeOverflow)?;
    let sdta_body_len = 8usize.checked_add(smpl_bytes).ok_or(Error::SizeOverflow)?;
    let sdta_list_size = u32::try_from(4usize.checked_add(sdta_body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;

    // pdta subchunk payload sizes (each includes its terminal record)
    let n_plus_1 = count.checked_add(1).ok_or(Error::SizeOverflow)?;
    let phdr_len = n_plus_1.checked_mul(38).ok_or(Error::SizeOverflow)?;
    let pbag_len = n_plus_1.checked_mul(4).ok_or(Error::SizeOverflow)?;
    let pmod_len = 10usize;
    let pgen_len = n_plus_1.checked_mul(4).ok_or(Error::SizeOverflow)?;
    let inst_len = n_plus_1.checked_mul(22).ok_or(Error::SizeOverflow)?;
    let ibag_len = n_plus_1.checked_mul(4).ok_or(Error::SizeOverflow)?;
    let imod_len = 10usize;
    let igen_len = total_igen_records
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::SizeOverflow)?;
    let shdr_len = n_plus_1.checked_mul(46).ok_or(Error::SizeOverflow)?;

    let pdta_body_len = (9usize * 8)
        .checked_add(phdr_len)
        .and_then(|v| v.checked_add(pbag_len))
        .and_then(|v| v.checked_add(pmod_len))
        .and_then(|v| v.checked_add(pgen_len))
        .and_then(|v| v.checked_add(inst_len))
        .and_then(|v| v.checked_add(ibag_len))
        .and_then(|v| v.checked_add(imod_len))
        .and_then(|v| v.checked_add(igen_len))
        .and_then(|v| v.checked_add(shdr_len))
        .ok_or(Error::SizeOverflow)?;
    let pdta_list_size = u32::try_from(4usize.checked_add(pdta_body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;

    // RIFF payload = "sfbk"(4) + INFO(8 + info_list_size) + sdta(8 + sdta_list_size) + pdta(8 + pdta_list_size)
    let riff_payload_len = 4usize
        .checked_add(8)
        .and_then(|v| v.checked_add(info_list_size as usize))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(sdta_list_size as usize))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(pdta_list_size as usize))
        .ok_or(Error::SizeOverflow)?;
    let riff_size_u32 = u32::try_from(riff_payload_len).map_err(|_| Error::SizeOverflow)?;
    let total_file_len = 8usize
        .checked_add(riff_payload_len)
        .ok_or(Error::SizeOverflow)?;

    // 3. Single-allocation streaming write.
    let mut out = Vec::with_capacity(total_file_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size_u32.to_le_bytes());
    out.extend_from_slice(b"sfbk");

    // 3a. INFO LIST
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&info_list_size.to_le_bytes());
    out.extend_from_slice(b"INFO");
    out.extend_from_slice(b"ifil");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&[2, 0, 4, 0]);
    write_zstr_subchunk(&mut out, b"isng", "EMU8000", isng_payload_len)?;
    write_zstr_subchunk(&mut out, b"INAM", name_str, inam_payload_len)?;

    // 3b. sdta LIST (in-place SIMD-friendly PCM expansion, zero extra PCM copies)
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&sdta_list_size.to_le_bytes());
    out.extend_from_slice(b"sdta");
    out.extend_from_slice(b"smpl");
    out.extend_from_slice(&smpl_bytes_u32.to_le_bytes());
    for span in &unique_spans {
        let pcm_out_bytes = span.pcm.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
        let pad_bytes = SF2_PAD_SAMPLES * 2;
        let base = out.len();
        let new_len = base
            .checked_add(pcm_out_bytes)
            .and_then(|v| v.checked_add(pad_bytes))
            .ok_or(Error::SizeOverflow)?;
        out.resize(new_len, 0);
        for (dst, &b) in out[base..base + pcm_out_bytes]
            .chunks_exact_mut(2)
            .zip(span.pcm.iter())
        {
            dst[0] = 0;
            dst[1] = b;
        }
    }

    // 3c. pdta LIST
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&pdta_list_size.to_le_bytes());
    out.extend_from_slice(b"pdta");

    // phdr
    write_chunk_hdr(&mut out, b"phdr", phdr_len)?;
    for (idx, e) in entries.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::SizeOverflow)?;
        let prefix: &[u8] = if e.is_sfx { b"FX_" } else { b"M_" };
        push_padded_name20(&mut out, prefix, idx);
        out.extend_from_slice(&e.prog_idx.to_le_bytes());
        out.extend_from_slice(&e.bank_idx.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 12]);
    }
    push_fixed20(&mut out, b"EOP");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);

    // pbag
    write_chunk_hdr(&mut out, b"pbag", pbag_len)?;
    for idx in 0..count {
        let g = u16::try_from(idx).map_err(|_| Error::SizeOverflow)?;
        out.extend_from_slice(&g.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    // pmod
    write_chunk_hdr(&mut out, b"pmod", pmod_len)?;
    out.extend_from_slice(&[0u8; 10]);

    // pgen
    write_chunk_hdr(&mut out, b"pgen", pgen_len)?;
    for idx in 0..count {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::SizeOverflow)?;
        out.extend_from_slice(&41u16.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 4]);

    // inst
    write_chunk_hdr(&mut out, b"inst", inst_len)?;
    for idx in 0..count {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::SizeOverflow)?;
        push_padded_name20(&mut out, b"I_", idx);
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    push_fixed20(&mut out, b"EOI");
    out.extend_from_slice(&count_u16.to_le_bytes());

    // ibag
    write_chunk_hdr(&mut out, b"ibag", ibag_len)?;
    let mut igen_idx: u16 = 0;
    for e in &entries {
        out.extend_from_slice(&igen_idx.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let step: u16 = if e.looped { 2 } else { 1 };
        igen_idx = igen_idx.checked_add(step).ok_or(Error::SizeOverflow)?;
    }
    out.extend_from_slice(&igen_idx.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    // imod
    write_chunk_hdr(&mut out, b"imod", imod_len)?;
    out.extend_from_slice(&[0u8; 10]);

    // igen
    write_chunk_hdr(&mut out, b"igen", igen_len)?;
    for (idx, e) in entries.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::SizeOverflow)?;
        if e.looped {
            out.extend_from_slice(&54u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
        }
        out.extend_from_slice(&53u16.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 4]);

    // shdr
    write_chunk_hdr(&mut out, b"shdr", shdr_len)?;
    for (idx, e) in entries.iter().enumerate() {
        let prefix: &[u8] = if e.is_sfx { b"FX_" } else { b"M_" };
        push_padded_name20(&mut out, prefix, idx);
        out.extend_from_slice(&e.start.to_le_bytes());
        out.extend_from_slice(&e.end.to_le_bytes());
        out.extend_from_slice(&e.loop_start.to_le_bytes());
        out.extend_from_slice(&e.loop_end.to_le_bytes());
        out.extend_from_slice(&e.sample_rate.to_le_bytes());
        out.push(e.root_key);
        out.push(e.pitch_corr as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
    }
    push_fixed20(&mut out, b"EOS");
    out.extend_from_slice(&[0u8; 26]);

    Ok(out)
}

fn intern_pcm_span<'a>(
    unique_spans: &mut Vec<UniquePcmSpan<'a>>,
    total_pcm_bytes: &mut usize,
    cursor_samples: &mut u32,
    rom_offset: usize,
    pcm: &'a [u8],
    len_u32: u32,
) -> Result<u32> {
    for existing in unique_spans.iter() {
        if existing.rom_offset == rom_offset && existing.pcm.len() == pcm.len() {
            return Ok(existing.smpl_start);
        }
    }

    let new_total = total_pcm_bytes
        .checked_add(pcm.len())
        .ok_or(Error::SizeOverflow)?;
    if new_total > MAX_TOTAL_PCM_BYTES {
        return Err(Error::LimitExceeded(
            "SF2 aggregate PCM exceeds MAX_TOTAL_PCM_BYTES",
        ));
    }

    let start = *cursor_samples;
    let next_cursor = start
        .checked_add(len_u32)
        .and_then(|v| v.checked_add(SF2_PAD_SAMPLES as u32))
        .ok_or(Error::SizeOverflow)?;

    *total_pcm_bytes = new_total;
    *cursor_samples = next_cursor;
    unique_spans.push(UniquePcmSpan {
        rom_offset,
        smpl_start: start,
        pcm,
    });
    Ok(start)
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn zstr_even_len(s: &str) -> Result<usize> {
    let with_nul = s.len().checked_add(1).ok_or(Error::SizeOverflow)?;
    if (with_nul & 1) != 0 {
        with_nul.checked_add(1).ok_or(Error::SizeOverflow)
    } else {
        Ok(with_nul)
    }
}

fn write_chunk_hdr(out: &mut Vec<u8>, tag: &[u8; 4], payload_len: usize) -> Result<()> {
    let len_u32 = u32::try_from(payload_len).map_err(|_| Error::SizeOverflow)?;
    out.extend_from_slice(tag);
    out.extend_from_slice(&len_u32.to_le_bytes());
    Ok(())
}

fn write_zstr_subchunk(
    out: &mut Vec<u8>,
    tag: &[u8; 4],
    s: &str,
    even_len: usize,
) -> Result<()> {
    write_chunk_hdr(out, tag, even_len)?;
    out.extend_from_slice(s.as_bytes());
    let pad = even_len.saturating_sub(s.len());
    for _ in 0..pad {
        out.push(0);
    }
    Ok(())
}

fn push_fixed20(out: &mut Vec<u8>, s: &[u8]) {
    let mut buf = [0u8; 20];
    let n = s.len().min(19);
    buf[..n].copy_from_slice(&s[..n]);
    out.extend_from_slice(&buf);
}

/// Write a 20-byte NUL-padded SF2 name with zero-padded 3-digit (or wider) decimal index,
/// e.g. `"M_000"`, `"FX_001"`, `"I_010"`.
fn push_padded_name20(out: &mut Vec<u8>, prefix: &[u8], idx: usize) {
    let mut buf = [0u8; 20];
    let p_len = prefix.len().min(4);
    buf[..p_len].copy_from_slice(&prefix[..p_len]);

    let mut tmp = [b'0'; 10];
    let mut v = idx;
    let mut d = 0usize;
    while v > 0 && d < tmp.len() {
        tmp[d] = b'0' + (v % 10) as u8;
        v /= 10;
        d += 1;
    }
    let digits = d.max(3);
    let mut pos = p_len;
    let mut k = digits;
    while k > 0 && pos < 19 {
        k -= 1;
        buf[pos] = tmp[k];
        pos += 1;
    }
    out.extend_from_slice(&buf);
}
