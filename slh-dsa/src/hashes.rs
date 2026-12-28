//! Hash functions used in the SLH-DSA signature scheme
//!
//! Each parameter set defines several functions derived from the core hash function (SHA2 or SHAKE)
//! A `HashSuite` contains all of these functions, defined in FIPS-205 section 10
mod sha2;
mod shake;

use core::{fmt::Debug, ops::Range};

use hybrid_array::{Array, ArraySize};

pub use sha2::*;
pub use shake::*;

use crate::{
    PkSeed, SkPrf, SkSeed,
    address::{Address, WotsHash},
};

/// Children of a node in a batch of `H` calls. When climbing an authentication
/// path, the output slot already holds one child, so only its sibling is needed.
pub(crate) enum HInput<'a, N: ArraySize> {
    Pair(&'a Array<u8, N>, &'a Array<u8, N>),
    LeftSibling(&'a Array<u8, N>),
    RightSibling(&'a Array<u8, N>),
}

impl<'a, N: ArraySize> HInput<'a, N> {
    /// Return the children in left-to-right order before overwriting `node`.
    fn children(self, node: &'a Array<u8, N>) -> (&'a Array<u8, N>, &'a Array<u8, N>) {
        match self {
            Self::Pair(left, right) => (left, right),
            Self::LeftSibling(left) => (left, node),
            Self::RightSibling(right) => (node, right),
        }
    }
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

    /// Whether the `*_many` functions hash several inputs at once. If not, callers avoid the memory
    /// that batches need.
    fn hashes_in_parallel(&self) -> bool {
        false
    }

    /// `prf_sk` for many addresses: `out[i]` is computed under `adrs` after `at(&mut adrs, i)`.
    /// May be reimplemented to compute several values in parallel.
    fn prf_sk_many<A: Address + Clone>(
        &self,
        sk_seed: &SkSeed<Self::N>,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        out: &mut [Array<u8, Self::N>],
    ) {
        let mut adrs = adrs.clone();
        for (i, out) in out.iter_mut().enumerate() {
            at(&mut adrs, i);
            *out = self.prf_sk(sk_seed, &adrs);
        }
    }

    /// `f` for many independent inputs, in place: `vals[i]` is replaced by its hash under
    /// `adrs` after `at(&mut adrs, i)`.
    /// May be reimplemented to compute several values in parallel.
    fn f_many<A: Address + Clone>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        vals: &mut [Array<u8, Self::N>],
    ) {
        let mut adrs = adrs.clone();
        for (i, val) in vals.iter_mut().enumerate() {
            at(&mut adrs, i);
            *val = self.f(&adrs, val);
        }
    }

    /// Hash independent pairs. For each output slot, `at` sets the parent
    /// address and supplies both children or the sibling of the current node.
    fn h_many<'a, A: Address + Clone>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize) -> HInput<'a, Self::N>,
        out: &mut [Array<u8, Self::N>],
    ) {
        let mut adrs = adrs.clone();
        for (i, node) in out.iter_mut().enumerate() {
            let (left, right) = at(&mut adrs, i).children(node);
            *node = self.h(&adrs, left, right);
        }
    }

    /// `t` for many independent messages: `out[i]` is the hash of `m[i]` under `adrs` after
    /// `at(&mut adrs, i)`.
    /// May be reimplemented to compute several values in parallel.
    fn t_many<A: Address + Clone, L: ArraySize>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        m: &[Array<Array<u8, Self::N>, L>],
        out: &mut [Array<u8, Self::N>],
    ) {
        let mut adrs = adrs.clone();
        for (i, (m, out)) in m.iter().zip(out).enumerate() {
            at(&mut adrs, i);
            *out = self.t(&adrs, m);
        }
    }

    /// The WOTS+ chaining function (FIPS-205 Algorithm 5) applied to many chains: `vals[i]`, the
    /// value of chain `i` at position `range(i).start`, is replaced by its value at `range(i).end`,
    /// under `adrs` after `at(&mut adrs, i)`.
    /// May be reimplemented to advance several chains in parallel.
    ///
    /// The time this takes depends on the ranges, which must not be secret.
    fn f_chains(
        &self,
        adrs: &WotsHash,
        at: impl Fn(&mut WotsHash, usize),
        range: impl Fn(usize) -> Range<u32>,
        vals: &mut [Array<u8, Self::N>],
    ) {
        let mut adrs = adrs.clone();
        for (i, val) in vals.iter_mut().enumerate() {
            at(&mut adrs, i);
            for j in range(i) {
                adrs.hash_adrs.set(j);
                *val = self.f(&adrs, val);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{address::ForsTree, util::macros::test_parameter_sets};
    use hex_literal::hex;
    use rand::RngExt;
    use typenum::U;

    fn index(i: usize) -> u32 {
        i.try_into().expect("test indices are small")
    }

    /// More than two groups of the widest backend, with a partial one at the end.
    const MANY: usize = 2 * 8 + 3;

    /// Every function on many inputs equals the function on one input, for every number of inputs.
    fn test_many<H: HashSuite>() {
        let mut rng = rand::rng();
        let mut random = || Array::<u8, H::N>::from_fn(|_| rng.random());
        let hashes = H::new_from_pk_seed(&PkSeed(random()));
        let sk_seed = SkSeed(random());
        let inputs: [Array<u8, H::N>; MANY + 1] = core::array::from_fn(|_| random());
        let messages: [Array<Array<u8, H::N>, U<35>>; MANY] =
            core::array::from_fn(|_| Array::from_fn(|_| random()));

        let adrs = ForsTree::new(0x0123_4567_89ab_cdef, 5);
        let at = |adrs: &mut ForsTree, i: usize| adrs.tree_index.set(0x100 + index(i));
        let adrs_at = |i| {
            let mut adrs = adrs.clone();
            at(&mut adrs, i);
            adrs
        };

        for count in 0..=MANY {
            let mut out = inputs.clone();
            hashes.prf_sk_many(&sk_seed, &adrs, at, &mut out[..count]);
            for (i, out) in out[..count].iter().enumerate() {
                assert_eq!(*out, hashes.prf_sk(&sk_seed, &adrs_at(i)));
            }
            assert_eq!(out[count..], inputs[count..]);

            let mut out = inputs.clone();
            hashes.f_many(&adrs, at, &mut out[..count]);
            for i in 0..count {
                assert_eq!(out[i], hashes.f(&adrs_at(i), &inputs[i]));
            }
            assert_eq!(out[count..], inputs[count..]);

            let mut out = inputs.clone();
            let children = |adrs: &mut ForsTree, i| {
                at(adrs, i);
                match i % 3 {
                    0 => HInput::Pair(&inputs[i + 1], &inputs[0]),
                    1 => HInput::LeftSibling(&inputs[i + 1]),
                    _ => HInput::RightSibling(&inputs[i + 1]),
                }
            };
            hashes.h_many(&adrs, children, &mut out[..count]);
            for i in 0..count {
                let (left, right) = match i % 3 {
                    0 => (&inputs[i + 1], &inputs[0]),
                    1 => (&inputs[i + 1], &inputs[i]),
                    _ => (&inputs[i], &inputs[i + 1]),
                };
                assert_eq!(out[i], hashes.h(&adrs_at(i), left, right));
            }
            assert_eq!(out[count..], inputs[count..]);

            let mut out = inputs.clone();
            let at_message = |adrs: &mut ForsTree, i| {
                assert!(i < count, "there is no message {i}");
                at(adrs, i);
            };
            hashes.t_many(&adrs, at_message, &messages[..count], &mut out[..count]);
            for i in 0..count {
                assert_eq!(out[i], hashes.t(&adrs_at(i), &messages[i]));
            }
            assert_eq!(out[count..], inputs[count..]);
        }
    }

    test_parameter_sets!(test_many);

    /// Chains of every length from every start, more of them than states, equal repeated `f`.
    fn test_f_chains<H: HashSuite>() {
        let mut rng = rand::rng();
        let mut random = || Array::<u8, H::N>::from_fn(|_| rng.random());
        let hashes = H::new_from_pk_seed(&PkSeed(random()));
        let ranges: [Range<u32>; 136] = {
            let mut all = (0..16).flat_map(|start| (start..16).map(move |end| start..end));
            core::array::from_fn(|_| all.next().expect("136 ranges"))
        };
        let inputs: [Array<u8, H::N>; 136] = core::array::from_fn(|_| random());
        let adrs = WotsHash::default();
        let at = |adrs: &mut WotsHash, i: usize| {
            adrs.key_pair_adrs.set(index(i) / 35);
            adrs.chain_adrs.set(index(i) % 35);
        };

        for count in [0, 1, 7, 8, 9, 136] {
            let mut out = inputs.clone();
            hashes.f_chains(&adrs, at, |i| ranges[i].clone(), &mut out[..count]);
            for i in 0..count {
                let mut adrs = adrs.clone();
                at(&mut adrs, i);
                let expected = ranges[i].clone().fold(inputs[i].clone(), |val, j| {
                    adrs.hash_adrs.set(j);
                    hashes.f(&adrs, &val)
                });
                assert_eq!(out[i], expected, "chain {i} of {count}");
            }
            assert_eq!(out[count..], inputs[count..]);
        }
    }

    test_parameter_sets!(test_f_chains);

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
