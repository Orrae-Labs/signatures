//! Hash functions used in the SLH-DSA signature scheme
//!
//! Each parameter set defines several functions derived from the core hash function (SHA2 or SHAKE)
//! A `HashSuite` contains all of these functions, defined in FIPS-205 section 10
mod sha2;
mod shake;

use core::fmt::Debug;

use hybrid_array::{Array, ArraySize};

pub use sha2::*;
pub use shake::*;

use crate::{
    PkSeed, SkPrf, SkSeed,
    address::{self, Address},
};

/// Values to copy out of the chains stepped by [`HashSuite::chain_many`].
pub(crate) struct ChainTap<'a, N: ArraySize> {
    /// For each chain, the position whose value is wanted. Must not depend
    /// on secrets.
    pub(crate) at: &'a [u32],
    /// For each chain, where that value is written.
    pub(crate) kept: &'a mut [Array<u8, N>],
}

/// A trait specifying the hash functions described in FIPS-205 section 10
pub(crate) trait HashSuite: Sized + Clone + Debug {
    type N: ArraySize + Debug + Clone + PartialEq + Eq;
    type M: ArraySize + Debug + Clone + PartialEq + Eq;

    /// Instantiates the hash suite.
    fn new_from_pk_seed(pk_seed: &PkSeed<Self::N>) -> Self;

    /// Pseudorandom function that generates the randomizer for the randomized hashing of the message to be signed.
    fn prf_msg(
        sk_prf: &SkPrf<Self::N>,
        opt_rand: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::N>;

    /// Hashes a message using a given randomizer
    fn h_msg(
        rand: &Array<u8, Self::N>,
        pk_seed: &PkSeed<Self::N>,
        pk_root: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::M>;

    /// PRF that is used to generate the secret values in WOTS+ and FORS private keys.
    fn prf_sk(&self, sk_seed: &SkSeed<Self::N>, adrs: &impl Address) -> Array<u8, Self::N>;

    /// A hash function that maps an L*N-byte string to an N-byte string. Used for the chain function in WOTS+.
    /// Message length must be a multiple of `N`. Panics otherwise.
    fn t<L: ArraySize>(
        &self,
        adrs: &impl Address,
        m: &Array<Array<u8, Self::N>, L>,
    ) -> Array<u8, Self::N>;

    /// Specialization of `t` for 2*chunk messages. Used to compute Merkle tree nodes.
    /// May be reimplemented for better performance.
    fn h(
        &self,
        adrs: &impl Address,
        m1: &Array<u8, Self::N>,
        m2: &Array<u8, Self::N>,
    ) -> Array<u8, Self::N>;

    /// Hash function that takes an N-byte input to an N-byte output
    /// Used for the WOTS+ chain function
    fn f(&self, adrs: &impl Address, m: &Array<u8, Self::N>) -> Array<u8, Self::N>;

    /// Computes `out[i] = PRF(PK.seed, SK.seed, adrs[i])` for every `i`.
    ///
    /// The calls are independent, so a hash suite may compute them in parallel.
    fn prf_sk_many<A: Address>(
        &self,
        sk_seed: &SkSeed<Self::N>,
        adrs: &[A],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), out.len());
        for (adrs, out) in adrs.iter().zip(out) {
            *out = self.prf_sk(sk_seed, adrs);
        }
    }

    /// Computes `out[i] = F(PK.seed, adrs[i], m[i])` for every `i`.
    ///
    /// The calls are independent, so a hash suite may compute them in parallel.
    fn f_many<A: Address>(
        &self,
        adrs: &[A],
        m: &[Array<u8, Self::N>],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), m.len());
        debug_assert_eq!(adrs.len(), out.len());
        for ((adrs, m), out) in adrs.iter().zip(m).zip(out) {
            *out = self.f(adrs, m);
        }
    }

    /// Algorithm 4 for many chains that start at the same position: every
    /// `x[i]` advances `steps` steps from position `start`, under `adrs[i]`
    /// with its hash address set to each position in turn. The hash addresses
    /// passed in are overwritten.
    ///
    /// With a `tap`, the value of chain `i` at position `tap.at[i]` is copied
    /// to `tap.kept[i]`, for every `tap.at[i]` in `start..=start + steps`.
    ///
    /// The chains are independent, so a hash suite may compute them in
    /// parallel, and may keep the values between steps wherever suits it.
    fn chain_many(
        &self,
        adrs: &mut [address::WotsHash],
        x: &mut [Array<u8, Self::N>],
        start: u32,
        steps: u32,
        mut tap: Option<ChainTap<'_, Self::N>>,
    ) {
        /// Chains stepped together, bounding the scratch space.
        const GROUP: usize = 16;
        debug_assert_eq!(adrs.len(), x.len());
        let mut scratch: [Array<u8, Self::N>; GROUP] = core::array::from_fn(|_| Array::default());
        for (group, (adrs, x)) in adrs.chunks_mut(GROUP).zip(x.chunks_mut(GROUP)).enumerate() {
            // The values alternate between `x` and the scratch space; only
            // the references are swapped.
            let (mut cur, mut next) = (x, &mut scratch[..adrs.len()]);
            for j in start..=start + steps {
                if let Some(tap) = &mut tap {
                    for (k, value) in cur.iter().enumerate() {
                        if tap.at[group * GROUP + k] == j {
                            tap.kept[group * GROUP + k].clone_from(value);
                        }
                    }
                }
                if j == start + steps {
                    break;
                }
                for adrs in adrs.iter_mut() {
                    adrs.hash_adrs.set(j);
                }
                self.f_many(adrs, cur, next);
                core::mem::swap(&mut cur, &mut next);
            }
            if steps % 2 == 1 {
                // The last step wrote to the scratch space.
                next.clone_from_slice(cur);
            }
        }
    }

    /// Computes `out[i] = T_l(PK.seed, adrs[i], m[i])` for every `i`.
    ///
    /// The calls are independent, so a hash suite may compute them in parallel.
    fn t_many<A: Address, L: ArraySize>(
        &self,
        adrs: &[A],
        m: &[Array<Array<u8, Self::N>, L>],
        out: &mut [Array<u8, Self::N>],
    ) {
        debug_assert_eq!(adrs.len(), m.len());
        debug_assert_eq!(adrs.len(), out.len());
        for ((adrs, m), out) in adrs.iter().zip(m).zip(out) {
            *out = self.t(adrs, m);
        }
    }

    /// Computes `out[i] = H(PK.seed, adrs[i], left[i] || right[i])` for every `i`.
    ///
    /// The calls are independent, so a hash suite may compute them in parallel.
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
        for (((adrs, left), right), out) in adrs.iter().zip(left).zip(right).zip(out) {
            *out = self.h(adrs, left, right);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hex_literal::hex;
    fn prf_msg<H: HashSuite>(expected: &[u8]) {
        let sk_prf = SkPrf(Array::<u8, H::N>::from_fn(|_| 0));
        let opt_rand = Array::<u8, H::N>::from_fn(|_| 1);
        let msg = [2u8; 32];

        let result = H::prf_msg(&sk_prf, &opt_rand, &[&[msg]]);

        assert_eq!(result.as_slice(), expected);
    }

    fn h_msg<H: HashSuite>(expected: &[u8]) {
        let rand = Array::<u8, H::N>::from_fn(|_| 0);
        let pk_seed = PkSeed(Array::<u8, H::N>::from_fn(|_| 1));
        let pk_root = Array::<u8, H::N>::from_fn(|_| 2);
        let msg = [3u8; 32];

        let result = H::h_msg(&rand, &pk_seed, &pk_root, &[&[msg]]);

        assert_eq!(result.as_slice(), expected);
    }

    #[test]
    fn prf_msg_shake128f() {
        prf_msg::<Shake128f>(&hex!("bc5c062307df0a41aeeae19ad655f7b2"));
    }

    #[test]
    fn prf_msg_sha2_128_f() {
        prf_msg::<Sha2_128f>(&hex!("6a4b5cf23911d4f3a6591d7003445316"));
    }

    // Exercises the mgf1_sha256 function
    #[test]
    fn h_msg_sha2_128_f() {
        h_msg::<Sha2_128f>(&hex!(
            "56658221f675d907a309255e8faef639d11e6a1118fa05d3bbd26179a7e0a54a7f5b"
        ));
    }

    // Exercises the mgf1_sha512 function
    #[test]
    fn h_msg_sha2_256_f() {
        h_msg::<Sha2_256f>(&hex!(
            "8c86dfb66392d1b647df0deab90be68fb6f988513e84d3ef75fa68591122bb5d74f6413672db5164e56492b7ca2c2e0335"
        ));
    }
}
