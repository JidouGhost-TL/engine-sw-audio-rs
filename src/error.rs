//! Error types for Engine Software / Bob Koon EIRE parsing and synthesis.

use core::fmt;

/// Errors returned when parsing EIRE sample headers, modules, or audio streams.
#[derive(Debug, Clone, PartialEq, Eq)]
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
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Convenience result alias for `engine-sw-audio`.
pub type Result<T> = core::result::Result<T, Error>;
