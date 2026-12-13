#![forbid(unsafe_code)]

//! SHA-256 hashing helpers for the indexer (S-07, D-05).
//!
//! The indexer hashes the exact bytes that a stable read published, so the
//! `files.sha256` value always describes the same bytes that produced the
//! stored chunks. Hashing is deliberately kept in its own module so the
//! stable-read protocol can be tested without duplicating digest code.

use std::io::{self, Read};

use sha2::{Digest, Sha256};

/// Length of a SHA-256 digest in bytes.
pub const SHA256_LEN: usize = 32;

/// SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; SHA256_LEN] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// SHA-256 of everything readable from `reader`.
///
/// Hashing streams through a fixed 32 KiB buffer, so callers can hash an `fd`
/// they already opened without buffering the whole file a second time.
pub fn sha256_reader<R: Read>(mut reader: R) -> io::Result<[u8; SHA256_LEN]> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 32 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize().into())
}

/// Lower-case hexadecimal representation of a digest, for diagnostics.
pub fn sha256_hex(digest: &[u8; SHA256_LEN]) -> String {
    let mut output = String::with_capacity(SHA256_LEN * 2);
    for byte in digest {
        output.push(char::from_digit(u32::from(byte >> 4), 16).expect("nibble is a hex digit"));
        output.push(char::from_digit(u32::from(byte & 0x0f), 16).expect("nibble is a hex digit"));
    }
    output
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        let empty = sha256_bytes(b"");
        assert_eq!(
            sha256_hex(&empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let abc = sha256_bytes(b"abc");
        assert_eq!(
            sha256_hex(&abc),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn reader_and_slice_hashes_agree() {
        let payload = b"reposearch stable-read hashing fixture\n".repeat(512);
        let streamed = sha256_reader(payload.as_slice()).expect("hash reader");
        assert_eq!(streamed, sha256_bytes(&payload));
    }

    #[test]
    fn different_content_produces_different_digests() {
        assert_ne!(sha256_bytes(b"alpha"), sha256_bytes(b"beta"));
    }
}
