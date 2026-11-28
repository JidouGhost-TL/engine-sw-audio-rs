//! Error types for Engine Software / Bob Koon EIRE parsing, synthesis, and export.

use core::fmt;

/// Errors returned when detecting, parsing, or exporting EIRE audio assets.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer ended before a complete header or payload could be read.
    UnexpectedEof,
    /// Sample header field failed structural validation.
    InvalidHeader(&'static str),
    /// Loop length or loop bounds exceeded the sample length.
    InvalidLoopRange {
        /// Requested loop length in samples.
        loop_length: u32,
        /// Total PCM length in samples.
        pcm_length: usize,
    },
    /// Sample index was not found in the active bank.
    InvalidSample(u32),
    /// Corrupted or unsupported EIRE stream data.
    CorruptedData(&'static str),
    /// EIRE driver signature was not found in the ROM.
    NotDetected,
    /// Driver was detected, but no valid music or SFX banks were located.
    NoBanksFound,
    /// No exportable non-empty samples were present.
    EmptyBank,
    /// Sample rate is zero or exceeds the supported maximum (`192_000` Hz).
    InvalidSampleRate(u32),
    /// A safety limit (such as maximum sample or aggregate PCM size) was exceeded.
    LimitExceeded(&'static str),
    /// Checked container or offset size calculation overflowed.
    SizeOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => {
                write!(f, "Unexpected end of data while parsing EIRE stream")
            }
            Self::InvalidHeader(msg) => write!(f, "Invalid EIRE sample header: {msg}"),
            Self::InvalidLoopRange {
                loop_length,
                pcm_length,
            } => write!(
                f,
                "Invalid EIRE loop length {loop_length} for {pcm_length}-sample PCM"
            ),
            Self::InvalidSample(id) => write!(f, "Invalid EIRE sample index {id}"),
            Self::CorruptedData(msg) => write!(f, "Corrupted EIRE data: {msg}"),
            Self::NotDetected => write!(f, "EIRE driver signature not detected in ROM"),
            Self::NoBanksFound => {
                write!(f, "EIRE driver detected, but no valid audio banks found")
            }
            Self::EmptyBank => write!(f, "No exportable non-empty samples in EIRE bank"),
            Self::InvalidSampleRate(rate) => write!(f, "Invalid EIRE sample rate {rate} Hz"),
            Self::LimitExceeded(msg) => write!(f, "EIRE safety limit exceeded: {msg}"),
            Self::SizeOverflow => write!(f, "EIRE container size overflow"),
        }
    }
}

impl core::error::Error for Error {}

/// Convenience result alias for `engine-sw-audio`.
pub type Result<T> = core::result::Result<T, Error>;
