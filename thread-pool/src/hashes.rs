//! Finds a lowercase word by its SHA-256 hash, by trying every word.
//! Knows nothing about threads.

use sha2::{Digest, Sha256};
use std::ops::Range;

pub type Hash = [u8; 32];

pub fn sha256(text: &[u8]) -> Hash {
    Sha256::digest(text).into()
}

/// How many words of this length exist: 26^length.
pub fn word_count(length: usize) -> u64 {
    26u64.pow(length as u32)
}

/// Writes word number `index` into `word`: 0 -> "aaaaa", 1 -> "aaaab", ...
/// This is just `index` written in base 26, with letters as digits.
fn write_word(mut index: u64, word: &mut [u8]) {
    for letter in word.iter_mut().rev() {
        *letter = b'a' + (index % 26) as u8;
        index /= 26;
    }
}

/// Tries the words with numbers in `range`. Always checks the whole range,
/// so the amount of work does not depend on where the answer is.
pub fn search(range: Range<u64>, length: usize, target: Hash) -> Option<String> {
    let mut word = vec![b'a'; length];
    let mut found = None;
    for index in range {
        write_word(index, &mut word);
        if sha256(&word) == target {
            found = Some(String::from_utf8(word.clone()).unwrap());
        }
    }
    found
}

/// Cuts 0..total into ranges of `chunk_size` numbers (the last may be shorter).
pub fn ranges(total: u64, chunk_size: u64) -> Vec<Range<u64>> {
    assert!(chunk_size > 0);
    (0..total)
        .step_by(chunk_size as usize)
        .map(|start| start..(start + chunk_size).min(total))
        .collect()
}
