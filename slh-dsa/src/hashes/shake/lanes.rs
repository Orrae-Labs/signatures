//! The tweakable hashes of FIPS 205 section 11.1 on several inputs at once.
//!
//! Every input is `PK.seed || ADRS || M`. All three are whole 64-bit words, so the Keccak states are
//! built directly as lanes, without a byte buffer or a transposition for each state.
#![allow(
    clippy::inline_always,
    reason = "lane operations are vector instructions only when inlined into the closure"
)]

use crate::address::{Address, WotsHash};
use crate::wots::W;
use core::ops::Range;
use hybrid_array::{Array, ArraySize, typenum::Unsigned};
use keccak::{Lane, LaneBackend, LaneClosure, PLEN};

/// SHAKE256 rate in words.
const RATE: usize = 136 / 8;

/// Words in an address.
const ADRS: usize = 32 / 8;

/// Words in the longest hash value, for `n = 32`.
const MAX_N: usize = 32 / 8;

/// The padding of SHAKE, in the word after the message.
const PAD_FIRST: u64 = 0x1f;

/// The padding of SHAKE, in the last word of the block.
const PAD_LAST: u64 = 1 << 63;

/// Reads a string of whole words.
#[inline(always)]
fn words(bytes: &[u8]) -> &[[u8; 8]] {
    let (words, rest) = bytes.as_chunks();
    debug_assert!(rest.is_empty(), "hash inputs are whole words");
    words
}

/// Copies at most `LEN` words of `bytes`. The words after them are zero.
#[inline(always)]
pub(super) fn to_words<const LEN: usize>(bytes: &[u8]) -> [u64; LEN] {
    let mut out = [0; LEN];
    for (out, word) in out.iter_mut().zip(words(bytes)) {
        *out = u64::from_le_bytes(*word);
    }
    out
}

/// The lane with word `word` of `inputs[i]` in state `i`.
#[inline(always)]
fn gather<L: Lane, const LEN: usize>(inputs: &[[u64; LEN]], word: usize) -> L {
    L::from_fn(|i| inputs[i][word])
}

/// [`gather`] for inputs that are not copied to words first.
#[inline(always)]
fn gather_bytes<L: Lane>(inputs: &[&[[u8; 8]]], word: usize) -> L {
    L::from_fn(|i| u64::from_le_bytes(inputs[i][word]))
}

/// Writes the first words of state `i` to `out`.
#[inline(always)]
fn write<L: Lane, N: ArraySize>(digest: &[Array<u64, L::Width>], i: usize, out: &mut Array<u8, N>) {
    for (out, lane) in out.as_chunks_mut().0.iter_mut().zip(digest) {
        *out = lane[i].to_le_bytes();
    }
}

/// Overwrites values that can derive from secret values if the `zeroize` feature is enabled.
#[inline(always)]
fn wipe<T: Clone>(values: &mut [T], zero: T) {
    if cfg!(feature = "zeroize") {
        values.fill(zero);
        core::hint::black_box(values);
    }
}

/// The input of hashes that take one block, with `PK.seed` and the padding filled in.
struct Block<L> {
    lanes: [L; RATE],
    /// Index of the first word of the address.
    adrs: usize,
}

impl<L: Lane> Block<L> {
    /// `message` is the number of words after the address.
    #[inline(always)]
    fn new(pk_seed: &[u8], message: usize) -> Self {
        let mut lanes = [L::splat(0); RATE];
        for (lane, word) in lanes.iter_mut().zip(words(pk_seed)) {
            *lane = L::splat(u64::from_le_bytes(*word));
        }
        let adrs = pk_seed.len() / 8;
        lanes[adrs + ADRS + message] = L::splat(PAD_FIRST);
        lanes[RATE - 1] = lanes[RATE - 1].xor(L::splat(PAD_LAST));
        Self { lanes, adrs }
    }

    #[inline(always)]
    fn set_adrs(&mut self, word: usize, lane: L) {
        self.lanes[self.adrs + word] = lane;
    }

    #[inline(always)]
    fn set_message(&mut self, word: usize, lane: L) {
        self.lanes[self.adrs + ADRS + word] = lane;
    }

    #[inline(always)]
    fn hash<B: LaneBackend<Lane = L>>(&self) -> [L; MAX_N] {
        B::f1600_one_block(&self.lanes)
    }
}

/// Independent hashes of one block, with `values` values of `N` bytes after the address.
pub(super) struct Many<'a, N: ArraySize, A, F> {
    pub(super) pk_seed: &'a [u8],
    pub(super) adrs: &'a A,
    pub(super) values: usize,
    /// Sets the address of hash `i` and returns the words of its message, given output slot `i`.
    pub(super) input: F,
    pub(super) out: &'a mut [Array<u8, N>],
}

impl<N, A, F, const LEN: usize> LaneClosure for Many<'_, N, A, F>
where
    N: ArraySize,
    A: Address + Clone,
    F: Fn(&mut A, usize, &Array<u8, N>) -> [u64; LEN],
{
    #[inline(always)]
    fn call_once<B: LaneBackend>(self) {
        let width = <B::Lane as Lane>::Width::USIZE;
        let message_words = self.values * N::USIZE / 8;
        let mut block = Block::<B::Lane>::new(self.pk_seed, message_words);
        let mut addresses = Array::<[u64; ADRS], <B::Lane as Lane>::Width>::default();
        let mut messages = Array::<[u64; LEN], <B::Lane as Lane>::Width>::from_fn(|_| [0; LEN]);
        let mut digest = [B::Lane::splat(0); MAX_N].map(Lane::to_words);

        for (group, out) in self.out.chunks_mut(width).enumerate() {
            for (i, out) in out.iter().enumerate() {
                let mut adrs = self.adrs.clone();
                messages[i] = (self.input)(&mut adrs, group * width + i, out);
                addresses[i] = to_words(adrs.as_ref());
            }
            for word in 0..ADRS {
                block.set_adrs(word, gather(&addresses, word));
            }
            for word in 0..message_words {
                block.set_message(word, gather(&messages, word));
            }

            digest = block.hash::<B>().map(Lane::to_words);
            for (i, out) in out.iter_mut().enumerate() {
                write::<B::Lane, N>(&digest, i, out);
            }
        }
        wipe(&mut block.lanes, B::Lane::splat(0));
        wipe(&mut messages, [0; LEN]);
        wipe(&mut digest, B::Lane::splat(0).to_words());
    }
}

/// Hashes of messages that have the same length and can take several blocks.
pub(super) struct Compress<'a, N: ArraySize, L: ArraySize, A, F> {
    pub(super) pk_seed: &'a [u8],
    pub(super) adrs: &'a A,
    pub(super) at: F,
    pub(super) messages: &'a [Array<Array<u8, N>, L>],
    pub(super) out: &'a mut [Array<u8, N>],
}

impl<N, L, A, F> LaneClosure for Compress<'_, N, L, A, F>
where
    N: ArraySize,
    L: ArraySize,
    A: Address + Clone,
    F: Fn(&mut A, usize),
{
    #[inline(always)]
    fn call_once<B: LaneBackend>(self) {
        let width = <B::Lane as Lane>::Width::USIZE;
        let groups = self.messages.chunks(width).zip(self.out.chunks_mut(width));
        for (group, (messages, out)) in groups.enumerate() {
            // States beyond the last message repeat it.
            let addresses: Array<[u64; ADRS], <B::Lane as Lane>::Width> = Array::from_fn(|i| {
                let mut adrs = self.adrs.clone();
                (self.at)(&mut adrs, group * width + i.min(messages.len() - 1));
                to_words(adrs.as_ref())
            });
            let messages: Array<&[[u8; 8]], <B::Lane as Lane>::Width> =
                Array::from_fn(|i| words(messages[i.min(messages.len() - 1)].as_flattened()));

            let mut sponge = Sponge::<B>::new();
            for word in words(self.pk_seed) {
                sponge.absorb(B::Lane::splat(u64::from_le_bytes(*word)));
            }
            for word in 0..ADRS {
                sponge.absorb(gather(&addresses, word));
            }
            for word in 0..N::USIZE * L::USIZE / 8 {
                sponge.absorb(gather_bytes(&messages, word));
            }

            let state = sponge.finish();
            let digest: [_; MAX_N] = core::array::from_fn(|word| state[word].to_words());
            for (i, out) in out.iter_mut().enumerate() {
                write::<B::Lane, N>(&digest, i, out);
            }
        }
    }
}

/// SHAKE256 states that absorb messages of the same length.
struct Sponge<B: LaneBackend> {
    state: [B::Lane; PLEN],
    /// Index of the next word of the block.
    next: usize,
}

impl<B: LaneBackend> Sponge<B> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            state: [B::Lane::splat(0); PLEN],
            next: 0,
        }
    }

    #[inline(always)]
    fn absorb(&mut self, lane: B::Lane) {
        self.state[self.next] = self.state[self.next].xor(lane);
        self.next += 1;
        if self.next == RATE {
            B::f1600(&mut self.state);
            self.next = 0;
        }
    }

    #[inline(always)]
    fn finish(mut self) -> [B::Lane; PLEN] {
        self.state[self.next] = self.state[self.next].xor(B::Lane::splat(PAD_FIRST));
        self.state[RATE - 1] = self.state[RATE - 1].xor(B::Lane::splat(PAD_LAST));
        B::f1600(&mut self.state);
        self.state
    }
}

/// Advances WOTS+ chains.
///
/// Each state advances one chain by one step per permutation, and its value stays in the lanes. When
/// a chain ends, its state picks up the next one, so chains of different lengths keep the states
/// full.
pub(super) struct Chains<'a, N: ArraySize, A, R> {
    pub(super) pk_seed: &'a [u8],
    pub(super) adrs: &'a WotsHash,
    pub(super) at: A,
    pub(super) range: R,
    pub(super) vals: &'a mut [Array<u8, N>],
}

/// A chain that a state advances.
#[derive(Clone, Copy, Default)]
struct Running {
    chain: usize,
    /// Position of the value.
    position: u32,
    /// Steps until the end of the chain. Zero if the state is idle.
    left: u32,
}

/// The word of an address that holds the chain address and the hash address.
const HASH_ADRS_WORD: usize = 3;

/// The hash address `position` as part of [`HASH_ADRS_WORD`]: the big-endian bytes 4 to 7.
#[inline(always)]
fn hash_adrs(position: u32) -> u64 {
    u64::from(position.swap_bytes()) << 32
}

impl<N, A, R> LaneClosure for Chains<'_, N, A, R>
where
    N: ArraySize,
    A: Fn(&mut WotsHash, usize),
    R: Fn(usize) -> Range<u32>,
{
    #[inline(always)]
    fn call_once<B: LaneBackend>(self) {
        let n = N::USIZE / 8;
        let mut block = Block::<B::Lane>::new(self.pk_seed, n);
        let mut running = Array::<Running, <B::Lane as Lane>::Width>::default();
        let mut addresses = Array::<[u64; ADRS], <B::Lane as Lane>::Width>::default();
        let mut values = [B::Lane::splat(0); MAX_N];
        // The words of `values` when a chain ends or begins.
        let mut digest = values.map(Lane::to_words);
        let chains = self.vals.len();
        let length = |chain| (self.range)(chain).len();
        // Long chains first, so that the states run out of chains at about the same time.
        let mut pending = (1..W as usize)
            .rev()
            .flat_map(|steps| (0..chains).filter(move |&chain| length(chain) == steps));

        loop {
            // Give the idle states a chain.
            for (i, state) in running.iter_mut().enumerate() {
                if state.left > 0 {
                    continue;
                }
                let Some(chain) = pending.next() else {
                    break;
                };
                let Range { start, end } = (self.range)(chain);
                *state = Running {
                    chain,
                    position: start,
                    left: end - start,
                };
                let mut adrs = self.adrs.clone();
                (self.at)(&mut adrs, chain);
                adrs.hash_adrs.set(0);
                addresses[i] = to_words(adrs.as_ref());
                for (lane, word) in digest.iter_mut().zip(words(&self.vals[chain])) {
                    lane[i] = u64::from_le_bytes(*word);
                }
            }
            for (value, words) in values.iter_mut().zip(&digest) {
                *value = B::Lane::from_fn(|i| words[i]);
            }
            for word in 0..HASH_ADRS_WORD {
                block.set_adrs(word, gather(&addresses, word));
            }
            let chain_adrs = gather::<B::Lane, _>(&addresses, HASH_ADRS_WORD);

            // Advance all of them until the first one ends.
            let busy = running
                .iter()
                .map(|state| state.left)
                .filter(|&left| left > 0);
            let Some(steps) = busy.min() else {
                break;
            };
            for step in 0..steps {
                let position = B::Lane::from_fn(|i| hash_adrs(running[i].position + step));
                block.set_adrs(HASH_ADRS_WORD, chain_adrs.xor(position));
                for (word, value) in values[..n].iter().enumerate() {
                    block.set_message(word, *value);
                }
                values = block.hash::<B>();
            }

            digest = values.map(Lane::to_words);
            for (i, state) in running.iter_mut().enumerate() {
                if state.left == 0 {
                    continue;
                }
                state.position += steps;
                state.left -= steps;
                if state.left == 0 {
                    write::<B::Lane, N>(&digest, i, &mut self.vals[state.chain]);
                }
            }
        }
        wipe(&mut block.lanes, B::Lane::splat(0));
        wipe(&mut values, B::Lane::splat(0));
        wipe(&mut digest, B::Lane::splat(0).to_words());
    }
}

/// Reports whether the backend has more than one state.
pub(super) struct IsParallel<'a>(pub(super) &'a mut bool);

impl LaneClosure for IsParallel<'_> {
    #[inline(always)]
    fn call_once<B: LaneBackend>(self) {
        *self.0 = <B::Lane as Lane>::Width::USIZE > 1;
    }
}
