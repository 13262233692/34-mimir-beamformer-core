use num_complex::Complex64;
use thiserror::Error;

use crate::aligned_alloc::{ALIGN_AVX512, IqBuffer, assert_aligned};

#[derive(Error, Debug)]
pub enum Vita49Error {
    #[error("packet too short: got {0} bytes, need at least 4")]
    Truncated(usize),
    #[error("invalid VITA 49 packet type: {0:#06x}")]
    BadPacketType(u16),
    #[error("TSI/TSF mismatch: cannot reconstruct timestamp")]
    TimestampMismatch,
    #[error("IQ payload length mismatch: expected {expected}, got {actual}")]
    PayloadLengthMismatch { expected: usize, actual: usize },
}

#[derive(Copy, Clone, Debug)]
pub struct Vita49Header {
    word0: u32,
    word1: u32,
    word2: u32,
    word3: u32,
}

impl Vita49Header {
    pub fn read_from_be_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < 16 {
            return None;
        }
        Some(Vita49Header {
            word0: u32::from_be_bytes(buf[0..4].try_into().unwrap()),
            word1: u32::from_be_bytes(buf[4..8].try_into().unwrap()),
            word2: u32::from_be_bytes(buf[8..12].try_into().unwrap()),
            word3: u32::from_be_bytes(buf[12..16].try_into().unwrap()),
        })
    }

    pub fn packet_type(&self) -> u16 {
        ((self.word0 >> 28) & 0xF) as u16
    }

    pub fn has_class_id(&self) -> bool {
        ((self.word0 >> 27) & 1) == 1
    }

    pub fn has_trailer(&self) -> bool {
        ((self.word0 >> 26) & 1) == 1
    }

    pub fn tsi(&self) -> u8 {
        ((self.word0 >> 22) & 0x3) as u8
    }

    pub fn tsf(&self) -> u8 {
        ((self.word0 >> 20) & 0x3) as u8
    }

    pub fn packet_count(&self) -> u8 {
        ((self.word0 >> 16) & 0xF) as u8
    }

    pub fn packet_size(&self) -> u16 {
        (self.word0 & 0xFFFF) as u16
    }

    pub fn stream_id(&self) -> u32 {
        self.word1
    }

    pub fn integer_timestamp(&self) -> u32 {
        self.word2
    }

    pub fn fractional_timestamp(&self) -> u64 {
        ((self.word3 as u64) << 32) | (self.word2 as u64)
    }

    pub fn header_size_bytes(&self) -> usize {
        let mut sz = 16;
        if self.has_class_id() {
            sz += 8;
        }
        if self.tsf() != 0 {
            sz += 8;
        }
        sz
    }
}

#[derive(Debug, Clone)]
pub struct Vita49Packet<'a> {
    pub header: Vita49Header,
    pub stream_id: u32,
    pub integer_ts: Option<u32>,
    pub fractional_ts: Option<u64>,
    pub class_id: Option<u64>,
    pub iq_payload: &'a [u8],
    pub trailer: Option<u32>,
}

impl<'a> Vita49Packet<'a> {
    pub fn parse(buf: &'a [u8]) -> Result<Self, Vita49Error> {
        if buf.len() < 16 {
            return Err(Vita49Error::Truncated(buf.len()));
        }

        let header = Vita49Header::read_from_be_bytes(&buf[0..16])
            .ok_or(Vita49Error::Truncated(buf.len()))?;

        let ptype = header.packet_type();
        if ptype > 0xF {
            return Err(Vita49Error::BadPacketType(ptype));
        }

        let stream_id = header.stream_id();

        let mut offset = 16;

        let class_id = if header.has_class_id() {
            if buf.len() < offset + 8 {
                return Err(Vita49Error::Truncated(buf.len()));
            }
            let cid = u64::from_be_bytes(buf[offset..offset + 8].try_into().unwrap());
            offset += 8;
            Some(cid)
        } else {
            None
        };

        let integer_ts = match header.tsi() {
            0 => None,
            1 | 2 | 3 => {
                Some(header.integer_timestamp())
            }
            _ => None,
        };

        let fractional_ts = match header.tsf() {
            0 => None,
            1 | 2 => {
                if buf.len() < offset + 8 {
                    return Err(Vita49Error::Truncated(buf.len()));
                }
                let ts = u64::from_be_bytes(buf[offset..offset + 8].try_into().unwrap());
                offset += 8;
                Some(ts)
            }
            _ => None,
        };

        let total_packet_bytes = (header.packet_size() as usize) * 4;
        let trailer_size = if header.has_trailer() { 4 } else { 0 };
        let payload_end = total_packet_bytes.saturating_sub(trailer_size);

        if payload_end < offset {
            return Err(Vita49Error::PayloadLengthMismatch {
                expected: offset,
                actual: payload_end,
            });
        }

        let iq_payload = &buf[offset..payload_end];

        let trailer = if header.has_trailer() {
            if buf.len() < total_packet_bytes {
                return Err(Vita49Error::Truncated(buf.len()));
            }
            Some(u32::from_be_bytes(
                buf[total_packet_bytes - 4..total_packet_bytes]
                    .try_into()
                    .unwrap(),
            ))
        } else {
            None
        };

        Ok(Vita49Packet {
            header,
            stream_id,
            integer_ts,
            fractional_ts,
            class_id,
            iq_payload,
            trailer,
        })
    }

    pub fn extract_iq_f32(&self) -> IqBuffer<ALIGN_AVX512> {
        let bytes = self.iq_payload;
        let n_samples = bytes.len() / 8;
        let mut samples = IqBuffer::<ALIGN_AVX512>::with_capacity(n_samples);
        for i in 0..n_samples {
            let off = i * 8;
            if off + 8 > bytes.len() {
                break;
            }
            let re = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            let im = i16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            samples.push(Complex64::new(re as f64, im as f64));
        }
        assert_aligned(samples.as_ptr(), ALIGN_AVX512);
        samples
    }

    pub fn extract_iq_f32_interleaved(&self) -> IqBuffer<ALIGN_AVX512> {
        self.extract_iq_f32()
    }
}

pub struct Vita49BatchParser;

impl Vita49BatchParser {
    pub fn parse_stream(buf: &[u8]) -> Vec<Result<Vita49Packet<'_>, Vita49Error>> {
        let mut results = Vec::new();
        let mut offset = 0;

        while offset + 4 <= buf.len() {
            let word0 = u32::from_be_bytes(buf[offset..offset + 4].try_into().unwrap());
            let packet_size_words = (word0 & 0xFFFF) as usize;
            if packet_size_words == 0 {
                break;
            }
            let packet_bytes = packet_size_words * 4;
            if offset + packet_bytes > buf.len() {
                break;
            }
            results.push(Vita49Packet::parse(&buf[offset..offset + packet_bytes]));
            offset += packet_bytes;
        }

        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_vita49_packet() -> Vec<u8> {
        let mut pkt = Vec::new();
        let word0: u32 = (0x1u32 << 28) | (0x0 << 27) | (0x0 << 26) | (0x1 << 22) | (0x0 << 20) | (0x0 << 16) | 6;
        pkt.extend_from_slice(&word0.to_be_bytes());
        pkt.extend_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        pkt.extend_from_slice(&12345u32.to_be_bytes());
        pkt.extend_from_slice(&0u32.to_be_bytes());
        pkt.extend_from_slice(&0x0001_0002u32.to_be_bytes());
        pkt.extend_from_slice(&0x0003_0004u32.to_be_bytes());
        pkt
    }

    #[test]
    fn test_parse_minimal_packet() {
        let pkt_buf = build_minimal_vita49_packet();
        let pkt = Vita49Packet::parse(&pkt_buf).unwrap();
        assert_eq!(pkt.stream_id, 0xDEAD_BEEF);
        assert_eq!(pkt.integer_ts, Some(12345u32));
        assert!(pkt.iq_payload.len() >= 8);
    }

    #[test]
    fn test_batch_parse() {
        let pkt_buf = build_minimal_vita49_packet();
        let mut stream = Vec::new();
        stream.extend_from_slice(&pkt_buf);
        stream.extend_from_slice(&pkt_buf);
        let results = Vita49BatchParser::parse_stream(&stream);
        assert_eq!(results.len(), 2);
        for r in results {
            assert!(r.is_ok());
        }
    }
}
