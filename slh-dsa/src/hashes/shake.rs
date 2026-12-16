use core::fmt::Debug;

use crate::address::{self, Address};
use crate::fors::ForsParams;
use crate::hashes::{ChainTap, HashSuite};
use crate::hypertree::HypertreeParams;
use crate::wots::WotsParams;
use crate::xmss::XmssParams;
use crate::{ParameterSet, PkSeed, SkPrf, SkSeed};
use ::shake::Shake256;
use const_oid::db::fips205;
use digest::{ExtendableOutput, Update};
use hybrid_array::typenum::consts::{U16, U30, U32};
use hybrid_array::typenum::{U24, U34, U39, U42, U47, U49, Unsigned};
use hybrid_array::{Array, ArraySize};
use keccak::{Backend, BackendClosure, Keccak, PLEN, ParLane, ParLanes1600, ParLanesFn1600};
use typenum::U;

/// Implementation of the component hash functions using SHAKE256
///
/// Follows section 11.1 of FIPS-205
#[derive(Debug, Clone)]
pub struct Shake<N, M> {
    _n: core::marker::PhantomData<N>,
    _m: core::marker::PhantomData<M>,
    cached_hasher: Shake256,
    /// `PK.seed` in its first `N` bytes. A fixed-size array, so the struct
    /// needs no `N: ArraySize` bound.
    pk_seed: [u8; MAX_N],
}

/// Largest `n` in FIPS 205 (Table 2).
const MAX_N: usize = 32;

/// SHAKE256's rate in 64-bit words.
const RATE_WORDS: usize = 136 / 8;

impl<N: ArraySize, M> Shake<N, M> {
    /// Computes SHAKE256 of `PK.seed || part(i, 0) || .. || part(i, parts - 1)`
    /// into `out[i]` for every `i`, on the widest parallel Keccak backend
    /// available.
    ///
    /// Part `p` must have the same length in every message, a multiple of 8:
    /// true of every tweakable hash in FIPS 205 section 11.1, whose inputs
    /// are `PK.seed`, a 32-byte address and `n`-byte values. Each group of
    /// sponge states can then be built directly as lanes (word `w` of every
    /// state side by side, the layout the parallel backends compute in),
    /// with no per-state buffering or transposition.
    fn digest_many<'a>(
        &self,
        out: &mut [Array<u8, N>],
        parts: usize,
        part: impl Fn(usize, usize) -> &'a [u8],
    ) {
        struct Closure<'a, N: ArraySize, F> {
            pk_seed: &'a [u8; MAX_N],
            out: &'a mut [Array<u8, N>],
            parts: usize,
            part: F,
        }

        impl<'a, N: ArraySize, F: Fn(usize, usize) -> &'a [u8]> BackendClosure for Closure<'_, N, F> {
            // Inlined so the lane operations are compiled with the backend's
            // target features.
            #[allow(clippy::inline_always)]
            #[inline(always)]
            fn call_once<B: Backend>(self) {
                let width = B::ParSize1600::USIZE;
                let mut lanes = [B::ParLane1600::splat(0); PLEN];
                let mut sponge = Sponge::<B>::new(&mut lanes);

                for (group, outs) in self.out.chunks_mut(width).enumerate() {
                    // States past the last message repeat it; their output is
                    // discarded.
                    let last = outs.len() - 1;
                    let message = |state: usize| group * width + state.min(last);

                    sponge.reset();
                    for word in words(&self.pk_seed[..N::USIZE]) {
                        sponge.absorb(B::ParLane1600::splat(u64::from_le_bytes(*word)));
                    }
                    for part in 0..self.parts {
                        let len = words((self.part)(message(0), part)).len();
                        // Slices of exactly `len` words: no bounds checks below.
                        let words: Array<&[[u8; 8]], B::ParSize1600> = Array::from_fn(|state| {
                            &words((self.part)(message(state), part))[..len]
                        });
                        for word in 0..len {
                            sponge.absorb(B::ParLane1600::from_fn(|state| {
                                u64::from_le_bytes(words[state][word])
                            }));
                        }
                    }
                    sponge.finish();

                    store_lanes::<B, N>(&sponge.lanes[..], outs, |_| true);
                }

                // The states may derive from the secret seed: overwrite them,
                // as dropping a `Shake256` does, and keep the writes.
                #[cfg(feature = "zeroize")]
                {
                    sponge.wipe();
                    core::hint::black_box(&mut *sponge.lanes);
                }
            }
        }

        // An output is read from the first `n / 8` lanes of one block.
        const { assert!(N::USIZE % 8 == 0 && N::USIZE / 8 <= RATE_WORDS) };
        Keccak::new().with_backend(Closure {
            pk_seed: &self.pk_seed,
            out,
            parts,
            part,
        });
    }

    /// [`HashSuite::chain_many`] on the widest parallel Keccak backend
    /// available: a group of chains takes all its steps in one backend call,
    /// and between steps the values stay in the lanes they were squeezed to.
    fn chain_lanes(
        &self,
        adrs: &mut [address::WotsHash],
        x: &mut [Array<u8, N>],
        start: u32,
        steps: u32,
        tap: Option<ChainTap<'_, N>>,
    ) {
        const { assert!(N::USIZE % 8 == 0 && N::USIZE / 8 <= RATE_WORDS) };
        debug_assert_eq!(adrs.len(), x.len());
        Keccak::new().with_backend(Chains {
            pk_seed: &self.pk_seed,
            adrs,
            x,
            start,
            steps,
            tap,
        });
    }
}

/// Words in an address.
const ADRS_WORDS: usize = size_of::<address::WotsHash>() / 8;

/// The arguments of [`Shake::chain_lanes`].
struct Chains<'a, N: ArraySize> {
    pk_seed: &'a [u8; MAX_N],
    adrs: &'a mut [address::WotsHash],
    x: &'a mut [Array<u8, N>],
    start: u32,
    steps: u32,
    tap: Option<ChainTap<'a, N>>,
}

impl<N: ArraySize> BackendClosure for Chains<'_, N> {
    // Inlined so the lane operations are compiled with the backend's target
    // features.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn call_once<B: Backend>(mut self) {
        let width = B::ParSize1600::USIZE;
        let n_words = N::USIZE / 8;
        let end = self.start + self.steps;
        let mut lanes = [B::ParLane1600::splat(0); PLEN];
        let mut sponge = Sponge::<B>::new(&mut lanes);
        let mut values = [B::ParLane1600::splat(0); MAX_N / 8];

        let groups = self.adrs.chunks_mut(width).zip(self.x.chunks_mut(width));
        for (group, (adrs, x)) in groups.enumerate() {
            for adrs in adrs.iter_mut() {
                adrs.hash_adrs.set(self.start);
            }
            let mut adrs_lanes: [_; ADRS_WORDS] =
                core::array::from_fn(|word| load_lane::<B, _>(adrs, word));
            for (word, lane) in values[..n_words].iter_mut().enumerate() {
                *lane = load_lane::<B, _>(x, word);
            }
            let mut tap = self.tap.as_mut().map(|tap| {
                let first = group * width;
                (
                    &tap.at[first..][..x.len()],
                    &mut tap.kept[first..][..x.len()],
                )
            });

            for j in self.start..=end {
                if let Some((at, kept)) = &mut tap
                    && at.contains(&j)
                {
                    store_lanes::<B, N>(&values, kept, |state| at[state] == j);
                }
                if j == end {
                    break;
                }

                sponge.reset();
                for word in words(&self.pk_seed[..N::USIZE]) {
                    sponge.absorb(B::ParLane1600::splat(u64::from_le_bytes(*word)));
                }
                for lane in adrs_lanes {
                    sponge.absorb(lane);
                }
                for lane in &values[..n_words] {
                    sponge.absorb(*lane);
                }
                sponge.finish();
                values[..n_words].copy_from_slice(&sponge.lanes[..n_words]);

                // A step changes only the hash address, by the same bits in
                // every chain.
                let delta = hash_adrs_delta(&adrs[0], j, j + 1);
                for (lane, delta) in adrs_lanes.iter_mut().zip(delta) {
                    *lane = lane.xor(B::ParLane1600::splat(delta));
                }
            }
            store_lanes::<B, N>(&values, x, |_| true);
        }

        // The states derive from the secret seed: overwrite them, as dropping
        // a `Shake256` does, and keep the writes.
        #[cfg(feature = "zeroize")]
        {
            sponge.wipe();
            values.fill(B::ParLane1600::splat(0));
            core::hint::black_box((&mut *sponge.lanes, &mut values));
        }
    }
}

/// The bits of an address, as words, that differ between hash addresses
/// `from` and `to`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn hash_adrs_delta(adrs: &address::WotsHash, from: u32, to: u32) -> [u64; ADRS_WORDS] {
    let (mut a, mut b) = (adrs.clone(), adrs.clone());
    a.hash_adrs.set(from);
    b.hash_adrs.set(to);
    let (a, b) = (words(a.as_ref()), words(b.as_ref()));
    core::array::from_fn(|word| u64::from_le_bytes(a[word]) ^ u64::from_le_bytes(b[word]))
}

/// Word `word` of each value of a group, as a lane. States past the last
/// value repeat it.
#[allow(clippy::inline_always)]
#[inline(always)]
fn load_lane<B: Backend, T: AsRef<[u8]>>(values: &[T], word: usize) -> B::ParLane1600 {
    let last = values.len() - 1;
    B::ParLane1600::from_fn(|state| {
        u64::from_le_bytes(words(values[state.min(last)].as_ref())[word])
    })
}

/// Writes the first `n / 8` lanes to the outputs of a group: state `i` to
/// `out[i]`, for every `i` that `wanted` accepts.
#[allow(clippy::inline_always)]
#[inline(always)]
fn store_lanes<B: Backend, N: ArraySize>(
    lanes: &[B::ParLane1600],
    out: &mut [Array<u8, N>],
    wanted: impl Fn(usize) -> bool,
) {
    for (word, lane) in lanes[..N::USIZE / 8].iter().enumerate() {
        for ((state, out), value) in out.iter_mut().enumerate().zip(lane.to_words()) {
            if wanted(state) {
                out.as_chunks_mut::<8>().0[word] = value.to_le_bytes();
            }
        }
    }
}

/// A byte string as 64-bit words.
///
/// # Panics
/// If its length is not a multiple of 8.
#[allow(clippy::inline_always)]
#[inline(always)]
fn words(bytes: &[u8]) -> &[[u8; 8]] {
    let (words, rest) = bytes.as_chunks::<8>();
    assert!(rest.is_empty(), "hash inputs are whole 64-bit words");
    words
}

/// SHAKE256 sponge states absorbing in parallel, held as lanes.
///
/// The lanes are borrowed, not owned: the permutation is called through a
/// function pointer with their address, and kept apart from them the
/// bookkeeping below stays in registers across that call.
///
/// The methods are always inlined so that the lane operations are compiled
/// with the backend's target features.
struct Sponge<'a, B: Backend> {
    lanes: &'a mut ParLanes1600<B>,
    /// Index of the next lane of the block to absorb into.
    pos: usize,
    /// Whether the message's first block is being absorbed. The states are
    /// then all zero by definition, so an absorbed lane is stored as it is,
    /// and `lanes` holds leftover values past `pos` until `finish`.
    first: bool,
    par_f1600: ParLanesFn1600<B>,
}

impl<'a, B: Backend> Sponge<'a, B> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn new(lanes: &'a mut ParLanes1600<B>) -> Self {
        Self {
            lanes,
            pos: 0,
            first: true,
            par_f1600: B::get_par_lanes_f1600(),
        }
    }

    /// Starts a new message.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn reset(&mut self) {
        self.pos = 0;
        self.first = true;
    }

    /// Overwrites every state with zero.
    #[cfg(feature = "zeroize")]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn wipe(&mut self) {
        *self.lanes = [B::ParLane1600::splat(0); PLEN];
        self.reset();
    }

    /// Absorbs one word of every message, permuting when the block is full.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn absorb(&mut self, lane: B::ParLane1600) {
        if self.first {
            self.lanes[self.pos] = lane;
        } else {
            self.xor(self.pos, lane);
        }
        self.pos += 1;
        if self.pos == RATE_WORDS {
            if self.first {
                self.zero_from(RATE_WORDS);
                self.first = false;
            }
            (self.par_f1600)(self.lanes);
            self.pos = 0;
        }
    }

    /// Pads the message and permutes: the first block of output is then in
    /// the first [`RATE_WORDS`] lanes.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn finish(&mut self) {
        // SHAKE's domain separator after the message, and the final padding
        // bit in the last byte of the block.
        if self.first {
            self.zero_from(self.pos);
        }
        self.xor(self.pos, B::ParLane1600::splat(0x1F));
        self.xor(RATE_WORDS - 1, B::ParLane1600::splat(1 << 63));
        (self.par_f1600)(self.lanes);
    }

    /// Zeroes the lanes from `from` on.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn zero_from(&mut self, from: usize) {
        for lane in &mut self.lanes[from..] {
            *lane = B::ParLane1600::splat(0);
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn xor(&mut self, i: usize, lane: B::ParLane1600) {
        self.lanes[i] = self.lanes[i].xor(lane);
    }
}

impl<N: ArraySize, M: ArraySize> HashSuite for Shake<N, M>
where
    N: Debug + Clone + PartialEq + Eq,
    M: Debug + Clone + PartialEq + Eq,
{
    type N = N;
    type M = M;

    fn new_from_pk_seed(pk_seed: &PkSeed<Self::N>) -> Self {
        const { assert!(N::USIZE <= MAX_N) };
        let mut seed = [0u8; MAX_N];
        seed[..N::USIZE].copy_from_slice(pk_seed.as_ref());
        Self {
            _n: core::marker::PhantomData,
            _m: core::marker::PhantomData,
            cached_hasher: Shake256::default().chain(pk_seed.as_ref()),
            pk_seed: seed,
        }
    }

    fn prf_msg(
        sk_prf: &SkPrf<Self::N>,
        opt_rand: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::N> {
        let mut hasher = Shake256::default()
            .chain(sk_prf.as_ref())
            .chain(opt_rand.as_slice());
        msg.iter()
            .copied()
            .flatten()
            .for_each(|msg_part| hasher.update(msg_part.as_ref()));
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn h_msg(
        rand: &Array<u8, Self::N>,
        pk_seed: &PkSeed<Self::N>,
        pk_root: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::M> {
        let mut hasher = Shake256::default()
            .chain(rand.as_slice())
            .chain(pk_seed.as_ref())
            .chain(<Array<u8, N> as AsRef<[u8]>>::as_ref(pk_root));
        msg.iter()
            .copied()
            .flatten()
            .for_each(|msg_part| hasher.update(msg_part.as_ref()));
        let mut output = Array::<u8, Self::M>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn prf_sk(&self, sk_seed: &SkSeed<Self::N>, adrs: &impl Address) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(sk_seed.as_ref());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn t<L: ArraySize>(
        &self,
        adrs: &impl Address,
        m: &Array<Array<u8, Self::N>, L>,
    ) -> Array<u8, Self::N> {
        let mut hasher = self.cached_hasher.clone().chain(adrs.as_ref());
        m.iter().for_each(|x| hasher.update(x.as_slice()));
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn h(
        &self,
        adrs: &impl Address,
        m1: &Array<u8, Self::N>,
        m2: &Array<u8, Self::N>,
    ) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(m1.as_slice())
            .chain(m2.as_slice());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn f(&self, adrs: &impl Address, m: &Array<u8, Self::N>) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(m.as_slice());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn prf_sk_many<A: Address>(
        &self,
        sk_seed: &SkSeed<Self::N>,
        adrs: &[A],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), out.len());
        self.digest_many(out, 2, |i, part| match part {
            0 => adrs[i].as_ref(),
            _ => sk_seed.as_ref(),
        });
    }

    fn f_many<A: Address>(
        &self,
        adrs: &[A],
        m: &[Array<u8, Self::N>],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), m.len());
        debug_assert_eq!(adrs.len(), out.len());
        self.digest_many(out, 2, |i, part| match part {
            0 => adrs[i].as_ref(),
            _ => m[i].as_slice(),
        });
    }

    fn chain_many(
        &self,
        adrs: &mut [address::WotsHash],
        x: &mut [Array<u8, Self::N>],
        start: u32,
        steps: u32,
        tap: Option<ChainTap<'_, Self::N>>,
    ) {
        self.chain_lanes(adrs, x, start, steps, tap);
    }

    fn t_many<A: Address, L: ArraySize>(
        &self,
        adrs: &[A],
        m: &[Array<Array<u8, Self::N>, L>],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), m.len());
        debug_assert_eq!(adrs.len(), out.len());
        self.digest_many(out, 1 + L::USIZE, |i, part| match part {
            0 => adrs[i].as_ref(),
            _ => m[i][part - 1].as_slice(),
        });
    }

    fn h_many<A: Address>(
        &self,
        adrs: &[A],
        left: &[Array<u8, Self::N>],
        right: &[Array<u8, Self::N>],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), left.len());
        debug_assert_eq!(adrs.len(), right.len());
        debug_assert_eq!(adrs.len(), out.len());
        self.digest_many(out, 3, |i, part| match part {
            0 => adrs[i].as_ref(),
            1 => left[i].as_slice(),
            _ => right[i].as_slice(),
        });
    }
}

// TODO: Consolidate parameters between Shake and SHA2 instances

/// SHAKE256 at L1 security with small signatures
pub type Shake128s = Shake<U16, U30>;
impl WotsParams for Shake128s {
    type WotsMsgLen = U<32>;
    type WotsSigLen = U<35>;
}
impl XmssParams for Shake128s {
    type HPrime = U<9>;
}
impl HypertreeParams for Shake128s {
    type D = U<7>;
    type H = U<63>;
}
impl ForsParams for Shake128s {
    type K = U<14>;
    type A = U<12>;
    type MD = U<{ (12 * 14usize).div_ceil(8) }>;
}
impl ParameterSet for Shake128s {
    const NAME: &'static str = "SLH-DSA-SHAKE-128s";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_128_S;
}

/// SHAKE256 at L1 security with fast signatures
pub type Shake128f = Shake<U16, U34>;
impl WotsParams for Shake128f {
    type WotsMsgLen = U<32>;
    type WotsSigLen = U<35>;
}
impl XmssParams for Shake128f {
    type HPrime = U<3>;
}
impl HypertreeParams for Shake128f {
    type D = U<22>;
    type H = U<66>;
}
impl ForsParams for Shake128f {
    type K = U<33>;
    type A = U<6>;
    type MD = U<25>;
}
impl ParameterSet for Shake128f {
    const NAME: &'static str = "SLH-DSA-SHAKE-128f";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_128_F;
}

/// SHAKE256 at L3 security with small signatures
pub type Shake192s = Shake<U24, U39>;
impl WotsParams for Shake192s {
    type WotsMsgLen = U<{ 24 * 2 }>;
    type WotsSigLen = U<{ 24 * 2 + 3 }>;
}
impl XmssParams for Shake192s {
    type HPrime = U<9>;
}
impl HypertreeParams for Shake192s {
    type D = U<7>;
    type H = U<63>;
}
impl ForsParams for Shake192s {
    type K = U<17>;
    type A = U<14>;
    type MD = U<{ (14 * 17usize).div_ceil(8) }>;
}
impl ParameterSet for Shake192s {
    const NAME: &'static str = "SLH-DSA-SHAKE-192s";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_192_S;
}

/// SHAKE256 at L3 security with fast signatures
pub type Shake192f = Shake<U24, U42>;
impl WotsParams for Shake192f {
    type WotsMsgLen = U<{ 24 * 2 }>;
    type WotsSigLen = U<{ 24 * 2 + 3 }>;
}
impl XmssParams for Shake192f {
    type HPrime = U<3>;
}
impl HypertreeParams for Shake192f {
    type D = U<22>;
    type H = U<66>;
}
impl ForsParams for Shake192f {
    type K = U<33>;
    type A = U<8>;
    type MD = U<{ (33 * 8usize).div_ceil(8) }>;
}
impl ParameterSet for Shake192f {
    const NAME: &'static str = "SLH-DSA-SHAKE-192f";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_192_F;
}

/// SHAKE256 at L5 security with small signatures
pub type Shake256s = Shake<U32, U47>;
impl WotsParams for Shake256s {
    type WotsMsgLen = U<{ 32 * 2 }>;
    type WotsSigLen = U<{ 32 * 2 + 3 }>;
}
impl XmssParams for Shake256s {
    type HPrime = U<8>;
}
impl HypertreeParams for Shake256s {
    type D = U<8>;
    type H = U<64>;
}
impl ForsParams for Shake256s {
    type K = U<22>;
    type A = U<14>;
    type MD = U<{ (14 * 22usize).div_ceil(8) }>;
}
impl ParameterSet for Shake256s {
    const NAME: &'static str = "SLH-DSA-SHAKE-256s";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_256_S;
}

/// SHAKE256 at L5 security with fast signatures
pub type Shake256f = Shake<U32, U49>;
impl WotsParams for Shake256f {
    type WotsMsgLen = U<{ 32 * 2 }>;
    type WotsSigLen = U<{ 32 * 2 + 3 }>;
}
impl XmssParams for Shake256f {
    type HPrime = U<4>;
}
impl HypertreeParams for Shake256f {
    type D = U<17>;
    type H = U<68>;
}
impl ForsParams for Shake256f {
    type K = U<35>;
    type A = U<9>;
    type MD = U<{ (35 * 9usize).div_ceil(8) }>;
}
impl ParameterSet for Shake256f {
    const NAME: &'static str = "SLH-DSA-SHAKE-256f";
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_256_F;
}

#[cfg(test)]
mod tests {
    use super::*;
    use hex_literal::hex;
    fn prf_msg<H: HashSuite>() {
        let sk_prf = SkPrf(Array::<u8, H::N>::from_fn(|_| 0));
        let opt_rand = Array::<u8, H::N>::from_fn(|_| 1);
        let msg = [2u8; 32];

        let expected = hex!("bc5c062307df0a41aeeae19ad655f7b2");

        let result = H::prf_msg(&sk_prf, &opt_rand, &[&[msg]]);

        assert_eq!(result.as_slice(), expected);
    }

    #[test]
    fn prf_msg_16_30() {
        prf_msg::<Shake128f>();
    }
}
