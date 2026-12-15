use bytes::{Buf, BufMut, Bytes, BytesMut};
use thiserror::Error;

pub const HEADER_LEN: usize = 13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MediaKind {
    Jpeg = 1,
    Pcm16 = 2,
    Voice = 3,
}

impl MediaKind {
    pub fn from_byte(b: u8) -> Result<Self, MediaError> {
        match b {
            1 => Ok(Self::Jpeg),
            2 => Ok(Self::Pcm16),
            3 => Ok(Self::Voice),
            other => Err(MediaError::UnknownKind(other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MediaFrame {
    pub kind: MediaKind,
    pub ts: f64,
    pub seq: u32,
    pub payload: Bytes,
}

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("media frame shorter than {HEADER_LEN} bytes (got {0})")]
    TooShort(usize),
    #[error("unknown media frame kind {0}")]
    UnknownKind(u8),
    #[error("invalid non-finite or negative timestamp")]
    InvalidTimestamp,
}

pub fn write_header_at(kind: MediaKind, ts: f64, seq: u32, dst: &mut [u8]) -> Result<(), MediaError> {
    if !ts.is_finite() || ts < 0.0 {
        return Err(MediaError::InvalidTimestamp);
    }
    if dst.len() < HEADER_LEN {
        return Err(MediaError::TooShort(dst.len()));
    }
    dst[0] = kind as u8;
    dst[1..9].copy_from_slice(&ts.to_be_bytes());
    dst[9..13].copy_from_slice(&seq.to_be_bytes());
    Ok(())
}

impl MediaFrame {
    pub fn encode(&self) -> Result<Vec<u8>, MediaError> {
        if !self.ts.is_finite() || self.ts < 0.0 {
            return Err(MediaError::InvalidTimestamp);
        }
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        out.put_u8(self.kind as u8);
        out.put_f64(self.ts);
        out.put_u32(self.seq);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    pub fn decode(data: &[u8]) -> Result<Self, MediaError> {
        if data.len() < HEADER_LEN {
            return Err(MediaError::TooShort(data.len()));
        }
        let mut cursor = data;
        let kind = MediaKind::from_byte(cursor.get_u8())?;
        let ts = cursor.get_f64();
        if !ts.is_finite() || ts < 0.0 {
            return Err(MediaError::InvalidTimestamp);
        }
        let seq = cursor.get_u32();
        let payload = Bytes::copy_from_slice(cursor);
        Ok(Self {
            kind,
            ts,
            seq,
            payload,
        })
    }

    pub fn into_bytes_mut(&self) -> Result<BytesMut, MediaError> {
        let encoded = self.encode()?;
        let mut buf = BytesMut::with_capacity(encoded.len());
        buf.extend_from_slice(&encoded);
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_header_layout_matches_python_struct() {
        let frame = MediaFrame {
            kind: MediaKind::Jpeg,
            ts: 12.5,
            seq: 42,
            payload: Bytes::from_static(b"\xff\xd8\xff\xd9"),
        };
        let encoded = frame.encode().unwrap();
        assert_eq!(encoded.len(), 17);
        // Python struct.Struct(">BdI").pack(1, 12.5, 42)
        let mut expected = vec![1u8];
        expected.extend_from_slice(&12.5_f64.to_be_bytes());
        expected.extend_from_slice(&42_u32.to_be_bytes());
        expected.extend_from_slice(b"\xff\xd8\xff\xd9");
        assert_eq!(encoded, expected);

        let decoded = MediaFrame::decode(&encoded).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn rejects_short_or_bad_kind() {
        assert!(matches!(MediaFrame::decode(&[1, 2, 3]), Err(MediaError::TooShort(3))));
        let mut bad = vec![99u8];
        bad.extend_from_slice(&0.0_f64.to_be_bytes());
        bad.extend_from_slice(&1_u32.to_be_bytes());
        assert!(matches!(MediaFrame::decode(&bad), Err(MediaError::UnknownKind(99))));
    }
}
