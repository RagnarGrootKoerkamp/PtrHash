# Changelog

<!-- next-header -->

## git
- Make `fxhash` optional and enabled by default. **Breaking for builds without
  default features:** enable `fxhash` explicitly to retain the `FxHash` alias and
  the previous `FastIntHash` mapping. Otherwise `FastIntHash` uses XXH3. Select
  an explicit hasher if stored tables must work across different feature sets.
- Fix [#46](https://github.com/RagnarGrootKoerkamp/ptrhash/issues/46): fix the
  number-of-parts computation for small n, where the large-n asymptotic formula
  blows up.

## 2.1.5
Make builds for small `n` more reliable:
- More tests
- #buckets/part is odd, #slots/part is odd (both for better bit-mixing in `Reduce`)

## 2.1.4
- Avoid divide-by-zero panic in `PtrHash::default()`.

## 2.1.3

- Make `rayon` an optional dependency, gated by default-on feature `rayon`.

## 2.1.2

- Avoid unnecessary calls to `Instant::now()` on WASM.

## 2.1.1

- Bump `cacheline_ef` to also use version `13` of `epserde`.

## 2.1.0
- Fix [#35](https://github.com/RagnarGrootKoerkamp/ptrhash/issues/35): when
  remapping values, it could happen that there is no positive key that hits the
  last slot of the remap array (since around 1% of its slots is empty). But
  negative keys _can_ hit this slot still, and so we must make sure to allocate
  space for it so that we don't get an out-of-bounds access or a random target
  position outside 0..n.

## 2.0.3
- Make `serde` dependency optional since it's only needed for some internal
  examples to gather additional statistics.

## 2.0.2
- Make `gxhash` dependency optional so docs.rs and other non-SSE2 builds work.

## 2.0.1
- Support 32-bit platforms and add CI ([#26](https://github.com/RagnarGrootKoerkamp/ptrhash/pull/26))
- Move a number of dependencies behind (default-on) features and remove some
  unused deps. ([#26](https://github.com/RagnarGrootKoerkamp/ptrhash/pull/26),
  [#29](https://github.com/RagnarGrootKoerkamp/ptrhash/pull/29),  [#30](https://github.com/RagnarGrootKoerkamp/ptrhash/pull/30))
- Make things work with stable rust.
- Add new simpler `FastPtrHash`, `DefaultPtrHash`, and `CompactPtrHash` type aliases.
  - Use `FastPtrHash` if a non-minimal PHF with 1% overhead is enough.
  - Use `CompactPtrHash` if you need parallel construction and/or a minimal space usage.
- `index_no_remap` and `index_single_part` are now replaced by generics. ([#28](https://github.com/RagnarGrootKoerkamp/ptrhash/issues/28))
- Add more benchmarks to readme.

## v2.0.0 (yanked)
- I accidentally released a version with broken `epserde` integration.

## v2.0.0-alpha.1
- Breaking: use `fastmod` for `slot_in_part` instead.
- Use Sebastiano Vigna's formula of the [epsilon-cost-sharding
  paper](https://arxiv.org/abs/2503.18397) to determine the number of slots per part.
- Clean up the default provided hashes; add GxHash for strings.
- Make `default_fast` the actual `PtrHashParams::default()`, and rename the
  previous 'default' from the paper to `default_balanced`.
- Make `RandomIntHash` the default hash function.
- Rename `IntHash` => `StrongerIntHash` and `RandomIntHash` => `FastIntHash`
  (because the latter should be the default).

**Minor.**
- Added tests
- The `epserde` feature is now not enabled by default


## v1.1
- Handle failures in CacheLineEF construction (by retrying with a new seed).
- Add construction parameter to force building only a single part.
- Breaking: some changes to the `slot_in_part` function to support
  small inputs with a single part and non-power-of-2 slots in a part.
  (Changed again for v2 -- sorry.)

**Minor.**
- Improved docs
- Mix the seed into FxHash.

## evals branch
- Added GxHash for hashing strings.

## v1.0
- Initial version.
