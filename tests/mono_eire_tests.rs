//! Clean-room unit, malformed-input, export, and synth-wiring tests for
//! Mono DirectSound A EIRE (`Mono16Ch` / `Mono8Ch`).

use engine_sw_audio::{
    decode_row, detect_mono_details, parse_mono_rom, AccuracySynth, EireRom, EngineSwLoopMode,
    EngineSwVersion, Error, GBA_ROM_BASE, KEY_OFF_NOTE, MUSIC_BANK_MAGIC, PLAY_OFFSET_DELTA,
    SAMPLE_HEADER_SIZE, SFX_ENTRY_SIZE, SIG_MONO_INIT, SIG_PITCH_TABLE, SIG_SONG_LOAD,
};

#[cfg(feature = "alloc")]
use engine_sw_audio::{
    build_sf2, export_music_sample_wav, export_sfx_sample_wav, export_wav, StudioSynth,
    MAX_SAMPLE_BYTES, MAX_WAV_SAMPLE_RATE,
};

fn build_synthetic_rom(is_8ch: bool) -> [u8; 0x3000] {
    let mut rom = [0u8; 0x3000];

    // Place driver code at 0x0800 (init) and 0x09FC (play), variant opcodes at 0x0800 - 0x314 = 0x04EC.
    let init_off = 0x0800usize;
    let var_off = init_off - 0x314;
    if is_8ch {
        rom[var_off..var_off + 2].copy_from_slice(&0x2D04u16.to_le_bytes());
        rom[var_off + 4..var_off + 6].copy_from_slice(&0x2504u16.to_le_bytes());
        rom[var_off + 6..var_off + 8].copy_from_slice(&0x2008u16.to_le_bytes());
    } else {
        rom[var_off..var_off + 2].copy_from_slice(&0x2D10u16.to_le_bytes());
        rom[var_off + 4..var_off + 6].copy_from_slice(&0x2510u16.to_le_bytes());
        rom[var_off + 6..var_off + 8].copy_from_slice(&0x2010u16.to_le_bytes());
    }
    rom[init_off..init_off + SIG_MONO_INIT.len()].copy_from_slice(&SIG_MONO_INIT);
    let play_off = init_off + PLAY_OFFSET_DELTA;
    rom[play_off..play_off + SIG_SONG_LOAD.len()].copy_from_slice(&SIG_SONG_LOAD);

    // Place pitch table at 0x0C00.
    rom[0x0C00..0x0C00 + SIG_PITCH_TABLE.len()].copy_from_slice(&SIG_PITCH_TABLE);

    // Build a valid 0x21 0x01 Music Bank at 0x1000:
    // 2 samples (64B looped + 32B one-shot), 1 song (4 channels, 1 pattern, 4 rows).
    let mb = 0x1000usize;
    rom[mb..mb + 2].copy_from_slice(&MUSIC_BANK_MAGIC);
    rom[mb + 2] = 2; // sample_count
    rom[mb + 3] = 1; // song_count

    // Sample 0 at mb + 8: 0x7C header + 64 bytes PCM = 0xBC bytes.
    let s0 = mb + 8;
    rom[s0..s0 + 4].copy_from_slice(&64u32.to_le_bytes()); // pcm_len
    rom[s0 + 4..s0 + 8].copy_from_slice(&16u32.to_le_bytes()); // loop_start
    rom[s0 + 8..s0 + 12].copy_from_slice(&48u32.to_le_bytes()); // loop_len
    rom[s0 + 12] = 64; // default_volume
    rom[s0 + 13] = 128; // default_panning
    rom[s0 + 14] = 0xF8; // finetune (-8)
    rom[s0 + 15] = 0x02; // relative_note (+2)
    rom[s0 + 0x14] = 2; // vol_env num_points = 2
    rom[s0 + 0x15] = 0xFF;
    rom[s0 + 0x16] = 0xFF;
    rom[s0 + 0x18..s0 + 0x1A].copy_from_slice(&0u16.to_le_bytes());
    rom[s0 + 0x1A..s0 + 0x1C].copy_from_slice(&64u16.to_le_bytes());
    rom[s0 + 0x1C..s0 + 0x1E].copy_from_slice(&10u16.to_le_bytes());
    rom[s0 + 0x1E..s0 + 0x20].copy_from_slice(&0u16.to_le_bytes());
    for i in 0..64 {
        rom[s0 + SAMPLE_HEADER_SIZE + i] = ((i as i8).wrapping_mul(3)) as u8;
    }

    // Sample 1 at s0 + 0xBC: 0x7C header + 32 bytes PCM = 0x9C bytes.
    let s1 = s0 + 0xBC;
    rom[s1..s1 + 4].copy_from_slice(&32u32.to_le_bytes()); // pcm_len
    rom[s1 + 12] = 48; // default_volume
    for i in 0..32 {
        rom[s1 + SAMPLE_HEADER_SIZE + i] = (i as u8).wrapping_mul(5);
    }

    // Row pool starts at rel = 8 + 0xBC + 0x9C = 0x160.
    let pool_rel = 0x160usize;
    let pool_abs = mb + pool_rel;
    rom[pool_abs] = 0xE0;
    rom[pool_abs + 1] = 0x20;
    rom[pool_abs + 2] = 0x00;
    rom[pool_abs + 3] = 49;
    rom[pool_abs + 4] = 1;
    rom[pool_abs + 5] = 0x50;
    rom[pool_abs + 6] = KEY_OFF_NOTE;

    // Song 0 starts at rel = 0x180.
    let song0_rel = 0x180usize;
    rom[mb + 4..mb + 8].copy_from_slice(&(song0_rel as u32).to_le_bytes());
    let sng = mb + song0_rel;
    rom[sng] = 4; // num_channels
    rom[sng + 1] = 2; // song_length
    rom[sng + 2] = 0; // restart_position
    rom[sng + 3] = 1; // num_patterns
    rom[sng + 4] = 6; // default_speed
    rom[sng + 5] = 125; // default_bpm
    rom[sng + 8] = 0; // order[0]
    rom[sng + 9] = 0; // order[1]
    // Pattern 0 at sng + 8 + align4(2) = sng + 12:
    let pat = sng + 12;
    rom[pat..pat + 2].copy_from_slice(&4u16.to_le_bytes()); // 4 rows
    rom[pat + 4..pat + 8].copy_from_slice(&(pool_rel as u32).to_le_bytes()); // row 0

    // Build a valid contiguous 4-entry SFX bank at 0x2000 + ROM pointer at 0x0100.
    let sb = 0x2000usize;
    let sfx_ptr = GBA_ROM_BASE + (sb as u32);
    rom[0x0100..0x0104].copy_from_slice(&sfx_ptr.to_le_bytes());
    let mut cur_off = (4 * SFX_ENTRY_SIZE) as u32;
    let rates = [10_512u32, 13_378, 8_000, 10_512];
    let lens = [32u32, 48, 24, 40];
    for i in 0..4 {
        let ep = sb + i * SFX_ENTRY_SIZE;
        rom[ep..ep + 4].copy_from_slice(&cur_off.to_le_bytes());
        rom[ep + 4..ep + 8].copy_from_slice(&lens[i].to_le_bytes());
        rom[ep + 8..ep + 12].copy_from_slice(&rates[i].to_le_bytes());
        for j in 0..(lens[i] as usize) {
            rom[sb + (cur_off as usize) + j] = (j as u8).wrapping_add(i as u8);
        }
        cur_off += lens[i];
    }

    rom
}

#[test]
fn detect_and_parse_16ch_synthetic() {
    let rom = build_synthetic_rom(false);
    assert_eq!(
        EngineSwVersion::detect_from_bytes(&rom),
        Some(EngineSwVersion::Mono16Ch)
    );
    let det = detect_mono_details(&rom).unwrap();
    assert_eq!(det.version, EngineSwVersion::Mono16Ch);
    assert_eq!(det.init_offset, 0x0800);
    assert_eq!(det.play_offset, 0x09FC);
    assert_eq!(det.pitch_table_offset, 0x0C00);

    let audio = EireRom::parse_with_detection(&rom, det).unwrap();
    assert_eq!(audio.version(), EngineSwVersion::Mono16Ch);
    assert_eq!(audio.music_bank_count(), 1);
    assert_eq!(audio.sfx_bank_count(), 1);
    assert_eq!(audio.total_music_samples(), 2);
    assert_eq!(audio.total_songs(), 1);
    assert_eq!(audio.total_sfx_samples(), 4);

    // Verify O(S) iterator matches indexed lookup.
    let iter_samples: Vec<_> = audio.music_samples(0).unwrap().collect();
    assert_eq!(iter_samples.len(), 2);
    assert_eq!(iter_samples[0], audio.music_sample(0, 0).unwrap());
    assert_eq!(iter_samples[1], audio.music_sample(0, 1).unwrap());

    let smp0 = &iter_samples[0];
    assert_eq!(smp0.pcm.len(), 64);
    assert!(smp0.header.is_looped());
    assert_eq!(smp0.header.loop_mode(), EngineSwLoopMode::Forward);
    assert_eq!(smp0.header.decoded_pan(), 0);
    assert_eq!(smp0.header.loop_start, 16);
    assert_eq!(smp0.header.loop_len, 48);
    assert_eq!(smp0.header.finetune, -8);
    assert_eq!(smp0.header.relative_note, 2);
    assert_eq!(smp0.header.volume_envelope.num_points, 2);

    let song = audio.song(0, 0).unwrap();
    assert_eq!(song.num_channels, 4);
    assert_eq!(song.default_bpm, 125);
    assert_eq!(audio.song_orders(song).unwrap(), &[0, 0]);

    let pats: Vec<_> = audio.patterns(song).collect();
    assert_eq!(pats.len(), 1);
    let pat = pats[0];
    assert_eq!(pat, audio.pattern(song, 0).unwrap());
    assert_eq!(pat.num_rows, 4);
    let row0 = audio
        .decode_pattern_row(0, song, pat, 0)
        .unwrap()
        .unwrap();
    assert_eq!(row0.active_cells().len(), 4);
    assert_eq!(row0.active_cells()[0].note, 49);
    assert_eq!(row0.active_cells()[0].instrument, 1);
    assert_eq!(row0.active_cells()[0].volume, 0x50);
    assert!(row0.active_cells()[1].is_empty());
    assert!(row0.active_cells()[2].is_key_off());
    assert!(audio.decode_pattern_row(0, song, pat, 1).unwrap().is_none());

    let sfx1 = audio.sfx_sample(0, 1).unwrap();
    assert_eq!(sfx1.entry.sample_rate, 13_378);
    assert_eq!(sfx1.pcm.len(), 48);
}

#[test]
fn detect_8ch_variant_and_reject_empty() {
    let rom8 = build_synthetic_rom(true);
    assert_eq!(
        EngineSwVersion::detect_from_bytes(&rom8),
        Some(EngineSwVersion::Mono8Ch)
    );
    assert_eq!(parse_mono_rom(&rom8).unwrap().version(), EngineSwVersion::Mono8Ch);

    let empty = [0u8; 0x2000];
    assert_eq!(EngineSwVersion::detect_from_bytes(&empty), None);
    assert_eq!(EireRom::parse(&empty).unwrap_err(), Error::NotDetected);
}

#[test]
fn row_decoder_handles_truncation() {
    assert!(decode_row(&[], 4).is_none());
    assert!(decode_row(&[0xFF, 0xFF, 0xFF], 4).is_none());
    assert!(decode_row(&[0x00], 0).is_none());
    assert!(decode_row(&[0x00; 12], 17).is_none());
}

#[test]
fn mono_samples_wire_into_accuracy_and_studio_synths() {
    let rom = build_synthetic_rom(false);
    let audio = EireRom::parse(&rom).unwrap();

    // 1. AccuracySynth mono mixing (zero-alloc path via copy_pcm_i8 + to_voice).
    let smp0 = audio.music_sample(0, 0).unwrap();
    let mut pcm_buf = [0i8; 64];
    let n = smp0.copy_pcm_i8(&mut pcm_buf);
    assert_eq!(n, 64);
    let mut voice = smp0.header.to_voice(0x0001_0000, 256);
    let mut acc = [0i32; 64];
    AccuracySynth::mix_voice_mono(&pcm_buf[..n], &mut voice, &mut acc);
    let mut dma_out = [0i8; 64];
    AccuracySynth::clamp_mono(&acc, &mut dma_out);
    assert!(dma_out.iter().any(|&s| s != 0));

    // 2. SFX sample into AccuracySynth mono mixer.
    let sfx0 = audio.sfx_sample(0, 0).unwrap();
    let mut sfx_buf = [0i8; 32];
    let sn = sfx0.copy_pcm_i8(&mut sfx_buf);
    let mut sfx_voice = sfx0.to_voice(13_378, 256);
    let mut sfx_acc = [0i32; 32];
    AccuracySynth::mix_voice_mono(&sfx_buf[..sn], &mut sfx_voice, &mut sfx_acc);
    assert!(sfx_acc.iter().any(|&s| s != 0));

    // 3. StudioSynth 48 kHz Lanczos-3 rendering via to_engine_sample().as_view().
    #[cfg(feature = "alloc")]
    {
        let eng_smp = smp0.to_engine_sample();
        let studio = StudioSynth::new(48_000);
        let mut pos = 0.0f64;
        let mut out_l = [0.0f32; 64];
        let mut out_r = [0.0f32; 64];
        studio.render_voice_f32(
            &eng_smp.as_view(),
            &mut pos,
            eng_smp.base_freq as f64,
            eng_smp.vol_default,
            eng_smp.pan_default,
            &mut out_l,
            &mut out_r,
        );
        assert!(out_l.iter().any(|&x| x != 0.0));
        assert!(out_r.iter().any(|&x| x != 0.0));
    }
}

#[test]
fn malformed_banks_rejected_cleanly() {
    // 1. Valid driver signatures, zero banks -> NoBanksFound.
    let mut rom = build_synthetic_rom(false);
    rom[0x1000] = 0; // corrupt music bank magic
    rom[0x0100..0x0104].copy_from_slice(&0u32.to_le_bytes()); // remove SFX pointer
    assert_eq!(EireRom::parse(&rom).unwrap_err(), Error::NoBanksFound);

    // 2. Corrupt loop_start + loop_len > pcm_len -> music bank rejected.
    let mut rom = build_synthetic_rom(false);
    let s0 = 0x1008;
    rom[s0 + 4..s0 + 8].copy_from_slice(&32u32.to_le_bytes());
    rom[s0 + 8..s0 + 12].copy_from_slice(&64u32.to_le_bytes()); // 32 + 64 > 64
    let audio = EireRom::parse(&rom).unwrap();
    assert_eq!(audio.music_bank_count(), 0);
    assert_eq!(audio.sfx_bank_count(), 1);

    // 3. Non-contiguous SFX entries -> SFX bank rejected.
    let mut rom = build_synthetic_rom(false);
    rom[0x2000 + SFX_ENTRY_SIZE..0x2000 + SFX_ENTRY_SIZE + 4]
        .copy_from_slice(&999u32.to_le_bytes());
    let audio = EireRom::parse(&rom).unwrap();
    assert_eq!(audio.music_bank_count(), 1);
    assert_eq!(audio.sfx_bank_count(), 0);

    // 4. Unaligned song0 offset -> music bank rejected.
    let mut rom = build_synthetic_rom(false);
    rom[0x1004..0x1008].copy_from_slice(&0x181u32.to_le_bytes());
    let audio = EireRom::parse(&rom).unwrap();
    assert_eq!(audio.music_bank_count(), 0);
}

#[cfg(feature = "alloc")]
#[test]
fn export_wav_and_sf2_204_and_validation() {
    let rom = build_synthetic_rom(false);
    let audio = EireRom::parse(&rom).unwrap();

    let smp0 = audio.music_sample(0, 0).unwrap();
    let wav = export_music_sample_wav(&smp0).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + 64 * 2);
    // Verify PCM expansion: byte b -> LE i16 [0, b].
    assert_eq!(wav[44], 0);
    assert_eq!(wav[45], smp0.pcm[0]);
    assert_eq!(wav[46], 0);
    assert_eq!(wav[47], smp0.pcm[1]);

    let sfx0 = audio.sfx_sample(0, 0).unwrap();
    let swav = export_sfx_sample_wav(&sfx0).unwrap();
    assert_eq!(swav.len(), 44 + 32 * 2);
    assert_eq!(
        u32::from_le_bytes([swav[24], swav[25], swav[26], swav[27]]),
        10_512
    );

    // WAV validation errors.
    assert_eq!(export_wav(&[0u8; 16], 0).unwrap_err(), Error::InvalidSampleRate(0));
    assert_eq!(
        export_wav(&[0u8; 16], MAX_WAV_SAMPLE_RATE + 1).unwrap_err(),
        Error::InvalidSampleRate(MAX_WAV_SAMPLE_RATE + 1)
    );
    let oversized = vec![0u8; MAX_SAMPLE_BYTES + 1];
    assert!(matches!(
        export_wav(&oversized, 8_363),
        Err(Error::LimitExceeded(_))
    ));

    // SF2 2.04 export & RIFF size integrity check.
    let sf2 = build_sf2(&audio, "TEST").unwrap();
    assert_eq!(&sf2[0..4], b"RIFF");
    let riff_len = u32::from_le_bytes([sf2[4], sf2[5], sf2[6], sf2[7]]) as usize;
    assert_eq!(riff_len + 8, sf2.len());
    assert_eq!(&sf2[8..12], b"sfbk");
    // Verify SoundFont 2.04 ifil version bytes (major=2, minor=4).
    let ifil_pos = sf2.windows(4).position(|w| w == b"ifil").unwrap();
    assert_eq!(&sf2[ifil_pos + 8..ifil_pos + 12], &[2, 0, 4, 0]);
    // Verify zero-padded preset/sample names ("M_000", "FX_002").
    assert!(sf2.windows(5).any(|w| w == b"M_000"));
    assert!(sf2.windows(6).any(|w| w == b"FX_002"));

    // Long INAM name (>255 bytes) is safely truncated without breaking RIFF size.
    let long_name = "A".repeat(400);
    let sf2_long = build_sf2(&audio, &long_name).unwrap();
    let long_riff_len = u32::from_le_bytes([sf2_long[4], sf2_long[5], sf2_long[6], sf2_long[7]]) as usize;
    assert_eq!(long_riff_len + 8, sf2_long.len());
}
