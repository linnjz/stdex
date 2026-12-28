# stdex

A header-only C++ extension library: portable 128-bit integers, hashing, fast modular arithmetic, flat hash tables, ordered B-tree containers, inlined bitsets, stable radix sort, comparison sort and heap algorithms, minimal perfect hashing, 64-bit pseudorandom number generators, and small utilities.

All public library headers live under `include/` in namespace `stdex` (shared container internals under `include/containers_detail/`, hash-table internals in `stdex::unordered_flat_detail` and `stdex::minimal_perfect_hash_detail`); the standalone macro headers live under `marco/` (see [Macro headers](#macro-headers-marco)). The library has no runtime dependencies; tests use CTest and benchmarks use Google Benchmark plus Boost / Abseil / frozen for comparison.

## Requirements

- C++ standard: the project builds with **C++23** (`CMAKE_CXX_STANDARD 23`, `tests` / `benchmarks` targets request `cxx_std_23`). Individual headers declare a lower minimum — **C++20** for most (see the header tables below) — and some wrap optional C++23 features (e.g. `std::from_range` constructors gated by `__cpp_lib_containers_ranges`). C++23 builds exercise the full surface; **C++20** builds also work and pass the suite, but the C++23-only paths are compiled out there and thus go untested. `field_variant.hpp` and `enums.hpp` require **C++26** static reflection (P2996 `<meta>`); `field_variant.hpp` is currently parked until toolchains provide it.
- Compilers tested: MSVC 19.51 (VS 2026, `cl` / `clang-cl`), Clang 22, GCC 16. SIMD paths use SSE2 on x86-64 and NEON on ARM (little-endian); scalar fallbacks are provided.
- Build: CMake >= 3.30, Ninja recommended. `cmake-scaffold` is vendored as a git submodule and supplies the shared CMake modules and tool configuration; initialize it before configuring. Optional vcpkg packages for benchmarks: `boost-unordered`, `boost-container`, `absl`, `benchmark`, `frozen`.

## Layout

```text
include/                        public headers (add to include path)
  containers_detail/            shared container implementation details (see table)
  unordered_flat_detail/        hash-table implementation details (see table)
  minimal_perfect_hash_detail/  minimal-perfect hash-table implementation details (see table)
marco/                          standalone macro headers (add to include path)
tests/                          one executable per test TU, registered with CTest
benchmarks/                     Google Benchmark binaries + Boost/Abseil/frozen comparisons
third_party/cmake-scaffold/     shared CMake modules and tool configuration (submodule)
CMakeLists.txt                  root project (tests + benchmarks)
CMakePresets.json               base/toolchain presets (MSVC, clang-cl, clang, gcc)
```

## Headers

| File                                   | Min. C++ | Purpose                                                      |
| -------------------------------------- | -------- | ------------------------------------------------------------ |
| `include/hybrid_alloc.hpp`             | C++17    | Stack-or-heap hybrid scratch allocation (`HYBRID_ALLOC`/`HYBRID_ALLOC_THRESHOLD`, aligned variants, `hybrid_free`, and size/persistent helpers). Small buffers use `alloca`-style stack storage, large ones fall back to the heap; a header marker tracks origin and detects double-free. Used by `radix_sort.hpp` for histogram scratch. |
| `include/bit.hpp`                      | C++20    | Bit-level traits and bit-manipulation utilities shared by hash, sort and 128-bit code: unsigned/signed bit-type helpers, `countl_zero`/`countr_zero`/`popcount`/`bit_width`/`bit_floor`/`bit_ceil`/`has_single_bit`, shifts and rotates, bit repeat/compress/expand, byte swap/reverse, and little-endian reads; 128-bit overloads require `int128.hpp`. |
| `include/fancy_pointer_iterator.hpp`   | C++20    | Fancy-pointer-aware random-access iterator (`stdex::fancy_pointer_iterator<ValueType, Pointer, Container>`) with the full comparison/arithmetic operator set, a `std::pointer_traits` specialization, conditional `noexcept`, and layered pointer concepts selecting `iterator_concept` (contiguous when the pointer offers linear addressing and a valid `std::to_address`). Standalone utility for containers that cannot expose raw-pointer iterators. |
| `include/uninitialized_algorithms.hpp` | C++20    | Allocator-aware `uninitialized_copy`/`move`/`fill`/`default_construct`/`value_construct` (with `_n`, sentinel and explicit-`Allocator` overloads), plus `default_construct_in_place`, the `has_custom_construct`/`has_custom_destroy` concepts, and `uninitialized_backout` rollback helpers. Used by `inline_storage.hpp` and `uninitialized_buffer.hpp`. |
| `include/uninitialized_buffer.hpp`     | C++20    | Fixed-size allocator-backed raw storage (`stdex::uninitialized_buffer<T, Allocator>`) for trivially default-constructible types, with rebound/fancy-pointer support, accessors, size queries and move semantics. Copy is enabled only when `T` is trivially copyable and both `T` and the allocator are copy-constructible (assignment additionally requires copy-assignability). |
| `include/inline_storage.hpp`           | C++20    | Generic `stdex::inline_storage<T, N, Allocator>` base: inline (SBO) storage for `N` elements with heap fallback, plus construct/destroy/relocate helpers and RAII guards; `swap` and `shrink_to_fit` keep ownership and size state consistent under throwing transfers. Iterators expose raw pointers even with fancy-pointer allocators. Distinct from `unordered_flat_detail/inline_storage.hpp`; reused by `inlined_bitset.hpp`/`inlined_vector.hpp`. |
| `include/inplace_storage.hpp`          | C++20    | Generic fixed-capacity element storage (`stdex::inplace_storage<T, N, SizePolicy>`) shared by `inplace_vector`/`inplace_array`. Selects `array_storage` (trivial values before C++26, constexpr-friendly), `trivial_union_storage` (C++26 `std::start_lifetime`) or `nontrivial_storage`; the injected `SizePolicy` gives logical-size (`inplace_vector`) or fixed-count (`inplace_array`) behaviour. Buffers are sized exactly `N` (`N == 0` reserves nothing). |
| `include/union_storage.hpp`            | C++20    | Tagged union storage engine (`stdex::union_storage<Ts...>`) shared by the sum-type headers: recursive union with chained constexpr construction, minimal-width discriminator, P0848-conditional special members, and dispatched get/emplace/destroy/copy/move/swap, plus allocator-aware `emplace_with_allocator` / `destroy_*_with_allocator` entry points. Ships `storage_traits` plus an opt-in `pointer_niche_storage` (the `optional<T&>` representation) and a `storage_for` policy selector. Also hosts the tag-less single-value kernel `untagged_union_storage<T>`, whose lifetime the caller manages. `detail/variant_dispatch.hpp` supplies the stamped-switch `at_index` used by visitation. |
| `include/optional.hpp`                 | C++20    | Optional value wrapper (`stdex::optional<T>`): full C++17/20 API plus C++23 monadic `and_then`/`transform`/`or_else` and C++26 additions — `optional<T&>` reference specialization (P2988, pointer representation, `sizeof == sizeof(T*)`, rebinding assignment), begin/end range support (P3168) and `ranges::enable_view`/`enable_borrowed_range`. Lifetime and P0848 conditional triviality are delegated to `union_storage<T>`; the C++26 surface is available on a C++20 baseline. An opt-in sentinel niche (`stdex::optional_niche<T>`) drops the discriminator entirely (size == sizeof(T)) for trivially-copyable pointer/enum/handle types. Also `value_or_else` (P3413R0): lazily-evaluated fallback. |
| `include/variant.hpp`                  | C++20    | Tagged union `stdex::variant<Ts...>`: C++17 API + C++20 three-way comparison + C++26 member `visit`/`visit<R>` (P2637). Overload-resolution converting constructor (accepted index), `get`/`get_if`/`holds_alternative`, `emplace`, `swap`, multi-variant Cartesian `visit` (stamped-switch dispatch), comparisons, `hash`, `variant_size`/`variant_alternative`, `monostate`. Storage/lifetime/triviality delegated to `union_storage<Ts...>`; `valueless_by_exception` supported. Also `match(v, handlers...)` overload-set dispatch (via `overloaded`). |
| `include/expected.hpp`                 | C++20    | Sum type `stdex::expected<T, E>`: exactly one of a value `T` or error `E` (never valueless), plus `expected<void,E>`, `unexpected<E>`, `unexpect_t`/`unexpect`, `bad_expected_access<E>`. Full C++23 API (`value`/`error`/`value_or`/`error_or`, monadic `and_then`/`transform`/`or_else`/`transform_error`) with MSVC-style strong-guarantee state transitions (`reinit_expected`) and C++26 constrained equality (P3379). Storage/lifetime delegated to `union_storage<T,E>`. Also `value_or_else` (P3413R0), fed the error, lazily evaluated. |
| `include/scope.hpp`                    | C++20    | Scope-guard and RAII-wrapper facility from Library Fundamentals TS v3 (P0052R10): `stdex::scope_exit`, `stdex::scope_fail`, `stdex::scope_success`, `stdex::unique_resource<R, D>` and `stdex::make_unique_resource_checked`, with deduction guides, CTAD, reference resources via `std::reference_wrapper`, and the proposal's construction-failure cleanup guarantees. |
| `include/int128.hpp`                   | C++20    | Full-width `stdex::uint128_t`/`int128_t` (16-byte, trivially copyable, standard layout): arithmetic, comparisons, shifts, bitwise and checked/wrapping/saturating operations, conversions, little/big-endian serialization, `std::numeric_limits`, `std::formatter`, and `stdex::hash`. `abs`/`gcd`/`lcm`/`midpoint`/`pow` accept the 128-bit types, and `bit.hpp` adds `<bit>`-style helpers. Uses native `__int128` where available; MSVC x64 and ARM64 use multiply-add intrinsics with portable Knuth division. |
| `include/fastmod.hpp`                  | C++20    | Lemire-style fast division/modulo built on `int128.hpp`: unsigned and signed 32-bit `computeM`/`fastmod`/`fastdiv`/`is_divisible`, 64-bit equivalents, and compile-time-divisor `fastmod<d>`/`fastdiv<d>`. |
| `include/hash.hpp`                     | C++20    | `stdex::hash<T>` and RapidHash-derived byte hashing (`hash_bytes`/`hash_range`/`hash_value`) with `standard`/`micro`/`nano` modes and contiguous-range support; transparent string/string_view hashing and overloads for smart pointers and trivially-copyable types. Default hasher for the unordered flat tables and the ptrhash/minimal-perfect containers. |
| `include/random.hpp`                   | C++20    | Header-only 64-bit PRNGs implementing `UniformRandomBitGenerator`: `stdex::splitmix64` (2^64 period, O(1) `discard`), `stdex::wyrand` (Weyl + 64x64->128 multiply-xorshift), and `stdex::lehmer64` (128-bit LCG, O(log n) `discard`, accepts a 128-bit seed). All support integral/SeedSequence seeding, comparison and stream I/O. |
| `include/fixed_string.hpp`             | C++20    | Compile-time fixed-capacity string (`basic_fixed_string`, `fixed_string`, `fixed_wstring`, ...) following P3094R5 with a trivial-type deviation so it stays usable in `constexpr` `inplace_vector`; provides `std::formatter`, ostream support and user-defined literals. |
| `include/constant_wrapper.hpp`         | C++20    | Compile-time value wrapper (`stdex::constant_wrapper<X>`, `stdex::cw<X>`, P2781R9): keeps values usable in constant expressions across ordinary function calls; structural array/string-literal NTTP carrier, all conditionally available operators (including call, subscript and pseudo-mutators), wrapped-type ADL and `std::integral_constant` interoperability. |
| `include/functional.hpp`               | C++20    | Callable wrappers (`stdex::move_only_function` P0288R9, `stdex::copyable_function` P2548R6) and non-owning `stdex::function_ref` (P0792/P3948/P3961), plus `stdex::function_traits`; full cv/ref/noexcept signature specializations, small-buffer owning storage, CTAD and `constant_wrapper` construction for `function_ref`. |
| `include/inplace_vector.hpp`           | C++20    | Fixed-capacity, dynamically-resizable contiguous container (`stdex::inplace_vector<T, N>`, P0843R14): `vector`-like API plus free `erase`/`erase_if`, `T` need not be default-constructible, exceeding `capacity()` throws `std::bad_alloc`, and a zero-capacity specialization stays empty/trivially copyable for every `T`. Union-based storage keeps trivial and non-trivial values usable in constant expressions. `try_push_back`/`try_emplace_back` return `stdex::optional<T&>`. |
| `include/inplace_array.hpp`            | C++20    | Fixed-size contiguous container (`stdex::inplace_array<T, N>`), the non-aggregate upgrade of `std::array`: exactly `N` live elements with managed lifetimes (works in constant expressions and with non-implicit-lifetime types). `std::array`-style interface plus `std::in_place`, `initializer_list`, `from_range` constructors and a `stdex::uninitialized` tag; storage comes from `inplace_storage.hpp` (fixed-size policy). |
| `include/inlined_vector.hpp`           | C++20    | `std::vector`-like contiguous sequence (`stdex::inlined_vector<T, N, Allocator>`) with inline (`N > 0`) storage and heap fallback: full `vector` API plus `inplace_vector` ergonomics (`push_back` returns a reference), `==` and synth-three-way `<=>`, strong guarantee for `push_back`/`insert`/growing `resize`, and non-trivial/move-only element support. Built on `inline_storage.hpp`. |
| `include/inlined_bitset.hpp`           | C++20    | `std::bitset`-like bit container (`stdex::inlined_bitset<Block, N, Allocator>`) with optional inline (`N > 0`) storage and heap fallback, dynamic growth, `from_blocks`/range constructors, bitwise operators, `find_*` (and zero-variants), `to_string`/`to_ulong`/`to_ullong`, stream I/O, and SSE2/AVX2/NEON-accelerated paths. Const queries delegate to a non-owning `const_view` (`as_const_view()`); `freeze()` (when `__cpp_lib_define_static` is available) bakes the blocks into static storage. Built on `inline_storage.hpp`. |
| `include/radix_sort.hpp`               | C++20    | Stable and unstable LSD/MSD radix sort for arithmetic types and projected key maps (incl. enums via projection): `radix_sort_options` for strategy, stability, execution policy, digit width, order, histogram storage and NaN handling, with early exit when already ordered; supports in-place unstable MSD, contiguous/reverse/bool-proxy ranges and fancy pointers, OpenMP and hybrid-alloc scratch. Includes 16-byte `stdex::uint128_t`/`int128_t` keys (enable `int128.hpp`). |
| `include/small_sort.hpp`               | C++20    | Small-range sorting toolkit: a `constexpr`, in-place, stable `stdex::insertion_sort` over bidirectional iterator ranges with an optional comparator, the type-size-based cutoff `insertion_sort_threshold<T>`, fixed-size sorting networks `network_sort<N>` for N up to 32, and the `small_sort` dispatcher (sorting network plus insertion tail) used by `sort.hpp` for ranges of at most 20 elements. |
| `include/heap_algorithms.hpp`          | C++20    | Constexpr heap algorithms over random-access iterator ranges: `heap_sift_down`, `heap_floyd_sift_down`, `heap_push` / `heap_sift_up`, `heap_pop`, `heap_replace_top`, `heap_make` and `heap_sort`. `heap_make` has a trivially-copyable fast path and a Floyd sift-down path for non-trivial elements; `heap_sort` is the O(n log n) fallback of `sort.hpp`. |
| `include/sort.hpp`                     | C++20    | In-place, unstable, introsort-style comparison sort over random-access iterator ranges: `stdex::sort` (constexpr) and `stdex::parallel_sort`. Ranges of at most 20 elements go to `small_sort` (a sorting network plus insertion sort); whole-range monotonic runs are detected (descending runs are reversed); pivots use median-of-three or Tukey's ninther; partition dispatch chooses branchless cyclic Lomuto, pdqsort-style block partition or branchy Hoare; a recursion budget falls back to `heap_sort`. Supports proxy references (e.g. `std::vector<bool>`) and fancy iterators. |
| `include/ptrhash.hpp`                  | C++20    | Perfect / minimal-perfect hash (`stdex::ptr_hash<Key, Hasher, Options>`); `Options` selects the tuning profile and storage (`ptr_hash_heap_options<Allocator>` on the heap or `ptr_hash_stack_options<N>` inline, constexpr-buildable), with `fast`/`default`/`balanced`/`compact` profiles. Provides range/initializer-list construction, `try_build`, `index`/`index_unchecked`/`hash_value`/`index_from_hash` (incl. heterogeneous overloads), and seed/bucket introspection. A non-owning `const_view` (`as_const_view()`) exposes the read-only queries; `freeze()` (when `__cpp_lib_define_static` is available) bakes the index blob into static storage. Builds on `hash.hpp`, `random.hpp`, `radix_sort.hpp`, `inlined_bitset.hpp`, `uninitialized_buffer.hpp`. |
| `include/minimal_perfect_hash_map.hpp` | C++20    | Immutable hash map (`stdex::minimal_perfect_hash_map<Key, T, Hasher, KeyEqual, Options>`) backed by a PtrHash minimal-perfect index; `Options` selects storage (heap value vector or inline stack buffer). Values are stored in index order and fingerprint-guarded, giving fast `find`/`contains`/`count`/`equal_range`/`at`/`at_unchecked` (verified with `key_equal`), plus `max_size`/`bucket_count`/`max_bucket_count`, const iterators and CTAD; `lookup` (returning `stdex::optional<T&>`) is always available. No insertion/erase. Non-owning `const_view` (`as_const_view()`) and `freeze()` (when `__cpp_lib_define_static` is available; requires a structural `value_type`) bake the index and values into static storage. |
| `include/minimal_perfect_hash_set.hpp` | C++20    | Immutable hash set (`stdex::minimal_perfect_hash_set<Key, Hasher, KeyEqual, Options>`) sharing the map's engine; `Options` carries storage mode/allocator. Provides `find`/`contains`/`count`/`equal_range`/`at`/`at_unchecked` (incl. transparent heterogeneous overloads), `max_size`/`bucket_count`/`max_bucket_count`, const iterators and CTAD; no insertion/erase. Non-owning `const_view` (`as_const_view()`) and `freeze()` (when `__cpp_lib_define_static` is available) bake the index and keys into static storage. |
| `include/unordered_flat_map.hpp`       | C++20    | Open-addressing flat hash map (`stdex::unordered_flat_map<Key, T, N, Hasher, KeyEqual, Allocator>`) with optional inline (`N > 0`) storage, heterogeneous lookup, node/extraction APIs, and P3091 `lookup` (returning `stdex::optional<T&>`). Thin facade over `unordered_flat_detail::hash_table`, which also offers a non-owning `const_view` (`as_const_view()`, incl. `at`/`lookup`) and `freeze()` (when `__cpp_lib_define_static` is available; requires a structural `value_type`) baking the element and group arrays into static storage. |
| `include/unordered_flat_set.hpp`       | C++20    | Open-addressing flat hash set (`stdex::unordered_flat_set<Key, N, ...>`); same engine and API shape as the map with set traits. Its `const_view` (`as_const_view()`) is read-only without `at`/`lookup`; `freeze()` (when `__cpp_lib_define_static` is available) bakes the element and group arrays into static storage. |
| `include/btree.hpp`                    | C++20    | Shared fixed-fanout ordered B-tree engine (`stdex::btree<Traits, N, Compare, Allocator>`) and its compile-time `btree_traits` policy vocabulary: B-tree/B+ tree node layouts, overflow/underflow strategies, erasure direction, key multiplicity and map value model; node, iterator and node-handle machinery, fanout helpers (`btree_default_fanout`, `btree_leaf_fanout`) and the common container API (like `std::map`/`std::set`). |
| `include/btree_map.hpp`                | C++20    | Fixed-fanout B-tree ordered map/multimap (`stdex::btree_map<Key, T, N, Compare, Allocator>`, `stdex::btree_multimap`): the map-only API over the shared `btree.hpp` engine — `mapped_type`, `operator[]`, `at`, `try_emplace`, `insert_or_assign` and `lookup` (returning `stdex::optional<T&>`) — plus deduction guides, PMR aliases and `std::format_kind` specializations. |
| `include/btree_set.hpp`                | C++20    | Fixed-fanout B-tree ordered set/multiset (`stdex::btree_set<Key, N, Compare, Allocator>`, `stdex::btree_multiset`): the set-shaped counterpart of `btree_map.hpp` over the shared `btree.hpp` engine, with deduction guides, PMR aliases and `std::format_kind` specializations. |
| `include/bplus_tree_map.hpp`           | C++20    | Fixed-fanout B+ tree ordered map/multimap (`stdex::bplus_tree_map`, `stdex::bplus_tree_multimap`): values live only in linked leaves, internal nodes hold separator keys plus child pointers; same API as `btree_map.hpp`. |
| `include/bplus_tree_set.hpp`           | C++20    | Fixed-fanout B+ tree ordered set/multiset (`stdex::bplus_tree_set`, `stdex::bplus_tree_multiset`): linked-leaf value storage with separator-only internal nodes, the set-shaped counterpart of `bplus_tree_map.hpp`. |
| `include/bstar_tree_map.hpp`           | C++20    | Fixed-fanout B* tree ordered map/multimap (`stdex::bstar_tree_map`, `stdex::bstar_tree_multimap`): B-tree layout with B* balancing — an overflowing child redistributes with a sibling before splitting (2 -> 3), an underflowing child redistributes with siblings before merging; same API as `btree_map.hpp`. |
| `include/bstar_tree_set.hpp`           | C++20    | Fixed-fanout B* tree ordered set/multiset (`stdex::bstar_tree_set`, `stdex::bstar_tree_multiset`): the set-shaped counterpart of `bstar_tree_map.hpp`. |
| `include/bstarplus_tree_map.hpp`       | C++20    | Fixed-fanout B*+ tree ordered map/multimap (`stdex::bstarplus_tree_map`, `stdex::bstarplus_tree_multimap`): B+ tree linked-leaf layout with B* sibling redistribution before splitting and before merging; same API as `btree_map.hpp`. |
| `include/bstarplus_tree_set.hpp`       | C++20    | Fixed-fanout B*+ tree ordered set/multiset (`stdex::bstarplus_tree_set`, `stdex::bstarplus_tree_multiset`): the set-shaped counterpart of `bstarplus_tree_map.hpp`. |
| `include/field_variant.hpp`            | C++26    | Reflection-based named-field variant over a struct's non-static data members (P2996 `<meta>`): access by index/type/name, `visit`, comparison and hashing. Requires a P2996-capable compiler; its test target is currently disabled. |
| `include/enums.hpp`                    | C++26    | Reflection-driven enum toolkit (P2996 `<meta>`, `namespace stdex::enums`): compile-time `traits<E>` metadata, unqualified and scope-qualified name lookup (`STDEX_ENUMS_NAME_MODE`), value lookup, bounded and cyclic traversal, `for_each`, compile-time `to_fixed_string`, and the `flags<E>` type-safe bit set over a detected flag enum; plus `std::formatter` and stream I/O. Requires a P2996-capable compiler. |

### `enums.hpp` qualified names (nightly version)

`STDEX_ENUMS_NAME_MODE` selects the name storage used by `stdex::enums::traits<E>`:

| Value | Storage | Qualified API |
|-------|---------|---------------|
| `0` (default) | unqualified enumerator names | `to_qualified_string` unavailable |
| `1` | structured scope segments with display fallbacks | available; diagnostic, not a stable format |
| `2` | canonical scope segments | available; intended for tests and versioned serialization |

`to_qualified_string(value, depth)` returns a `std::string_view` into static storage. Depth `0` is the unqualified name, depth `1` adds the enum, and each further step adds one enclosing scope, clamping at the full chain. `to_string`, `from_string`, `to_fixed_string`, flags formatting, `formatter`, and stream I/O always use unqualified names, regardless of the mode.

Define the macro to the same value in every translation unit: changing it between TUs changes the layout of `traits<E>` and is an ODR violation. Anonymous scopes use `{namespace-anonymous}`, `{struct-anonymous}`, `{class-anonymous}`, `{union-anonymous}`, `{enum-anonymous}`, and `{lambda-anonymous}` placeholders that are not globally unique. Mode 1 can embed compiler-specific display spellings; mode 2 emits canonicalized segments intended to be stable across compilers (currently verified with GCC 16.2 nightly).

### `include/unordered_flat_detail/` internals

Included indirectly by the map/set facades (upstream Boost.FoA layout: public headers include sibling detail headers by bare filename, so this directory must also be on the include path for `test_hash_table` / `bench_hash_table`).

| File                      | Purpose                                                      |
| ------------------------- | ------------------------------------------------------------ |
| `hash_table.hpp`          | Generic open-addressing engine (`hash_table<Traits, Hasher, KeyEqual, Allocator>`): probing, insert/emplace/erase/find, rehash/reserve, heterogeneous overloads, ranges support. |
| `inline_storage.hpp`      | Inline (SBO, `N > 0`) vs. heap storage policy for the flat tables, group array management, load-factor control. Distinct from the top-level `include/inline_storage.hpp`. |
| `group15.hpp`             | 15-slot fingerprint group with SSE2 / NEON / scalar paths (available / sentinel metadata, match/mismatch scans). |
| `hash_table_iterator.hpp` | Forward iterators (const/mutable + lazy variants) shared by map and set. |
| `ufmap_traits.hpp`        | Map traits: `pair<const Key, T>` value model, `key_fn`, reference proxies. |
| `ufset_traits.hpp`        | Set traits: key-is-value model.                              |

### `include/minimal_perfect_hash_detail/` internals

| File | Purpose |
| ---- | ------- |
| `hash_table.hpp` | Immutable `hash_table<Traits, Hasher, KeyEqual, Allocator, Options>` engine: builds a `ptr_hash` index and constructs each value directly at its minimal-perfect index in a single pass (heap: bare pointer buffer; stack: inline raw buffer), relying on the fingerprint `ptr_hash` keeps in its own index blob, and implements equality-checked `find` / `contains` / `count` / `equal_range` / `at` / `at_unchecked` including transparent heterogeneous overloads, bucket/size observers, and const iteration. |
| `random_placement_buffer.hpp` | Inline fixed-capacity raw element buffer with a runtime size; lets the stack build construct each value at its final minimal-perfect index (`emplace_at`) and publish the count afterwards (`set_size`), without allocating or requiring move-assignable values. |
| `mphmap_traits.hpp` | Map traits: `value_type` is `std::pair<Key, Mapped>`, with `key_of` / `mapped_of` accessors. |
| `mphset_traits.hpp` | Set traits: key-is-value model with the same accessors. |
| `pointer_wrapper.hpp` | Owning raw-pointer handle for heap value storage: stores only the allocator pointer (the allocator itself lives in `ptr_hash`), reached through `std::to_address` so fancy pointers work without a per-buffer allocator copy. |

### `include/containers_detail/` internals

Shared implementation utilities for the Sequence Containers, Associative Containers and Unordered Associative Containers families.

| File | Purpose |
| ---- | ------- |
| `container_compatible_range.hpp` | `container_compatible_range<R, T>` concept for range constructors. |
| `synth_three_way.hpp` | `synth_three_way`: `<=>` when available, otherwise a synthesized `weak_ordering` from `<`, plus `synth_three_way_result`. |
| `hash_traits.hpp` | Shared hash-container constraints: `is_allocator`, `is_hasher_for`, `has_is_transparent`, `transparent_hash_equal`, `not_iterator_convertible`. |
| `associative_traits.hpp` | Deduction-guide key/mapped type aliases: `guide_key_t`, `guide_mapped_t`, `range_key_t`, `range_mapped_t`, `iter_key_t`, `iter_mapped_t`. |
| `arrow_proxy.hpp` | Iterator-friended `arrow_proxy<Friend, Reference>` for iterators whose `operator*` returns a synthesized proxy. |
| `reference_pointer_traits.hpp` | `reference_pointer_traits<Reference>`: exposes `pointer = std::remove_reference_t<Reference>*` only when `Reference` is a real reference; proxy-reference iterators inherit the empty specialization and omit the meaningless `pointer` member. |
| `standard_allocator.hpp` | `standard_allocator` concept: probes an allocator through `std::allocator_traits` (pointer, rebind, traits typedefs and operations). |
| `try_key_extraction.hpp` | `try_key_extraction`: perfect-forwarding key hint extraction for `emplace` (avoids hashing before knowing whether construction is possible). |
| `throw_helpers.hpp` | Single exceptions-off policy: `throw_out_of_range`/`throw_length_error`/`throw_bad_alloc`/`throw_invalid_argument`/`throw_overflow_error`/`throw_runtime_error` wrappers over `throw_exception`, so a check cannot accidentally require exception support. |

## Macro headers (`marco/`)

Standalone, header-only macro utilities. They are independent of the `stdex` namespace and the CMake targets; add `marco/` to the include path. `LinnSingleton.h` and `LinnProperty.h` include `LinnPimpl.h` / `LinnUtils.h` by quoted filename, so keep the four files together.

| File                    | Min. C++ | Purpose                                                                                                                              |
| ----------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `marco/LinnUtils.h`     | C++11    | Preprocessor toolkit: compiler attributes, token pasting / stringification, boolean probes, tuple accessors, variadic arity counting. |
| `marco/LinnPimpl.h`     | C++17    | Qt-style d-pointer / q-pointer scaffolding; the d-pointer suppresses copying, and `LINN_DISABLE_COPY` / `LINN_DISABLE_MOVE` provide explicit copy/move control. |
| `marco/LinnSingleton.h` | C++17    | DLL-safe singleton factory with unique / shared / Meyers storage and optional one-way destruction.                                   |
| `marco/LinnProperty.h`  | C++17    | Property generator for inline, split (`_H` / `_CPP`), and Qt `Q_PROPERTY` members.                                                    |

### `LinnUtils.h` (C++11)

- Compiler helpers: `LINN_ALWAYS_INLINE`, `LINN_PRETTY_FUNCTION`, `LINN_RESTRICT`, `LINN_UNREACHABLE()`, `LINN_FLATTEN`, `LINN_LOOP_UNROLL(n)`.
- Token helpers: `LINN_EXPAND`, `LINN_STRINGIFY`, `LINN_CAT` through `LINN_CAT9`.
- Selection and probes: `LINN_IF`, `LINN_CHECK`, `LINN_PROBE`, `LINN_IS_PAREN`, `LINN_UNPAREN`, `LINN_OR`, `LINN_AND`.
- Tuple accessors: `LINN_PAIR`, `LINN_TRIPLE`, `LINN_QUAD`, `LINN_QUINT`, `LINN_SEXT`, `LINN_SEPT`, `LINN_OCT`, `LINN_NON`, with positional `*_FIRST`, `*_SECOND`, … accessors up to each tuple's arity (`LINN_NON` covers nine elements).
- Arity: `LINN_NARGS` (0–256), `LINN_HAS_COMMA`, `LINN_IS_EMPTY`. C++20 uses the `__VA_OPT__` fast path; earlier standards use a probe-based fallback. MSVC requires the conforming preprocessor (`/Zc:preprocessor`).

```cpp
static_assert(LINN_NARGS(a, b, c) == 3);
static_assert(LINN_IS_PAREN((x)) == 1);
// LINN_CAT(prefix_, Name) -> prefix_Name
```

### `LinnPimpl.h` (C++17)

- `LINN_DISABLE_COPY` / `LINN_DISABLE_MOVE` / `LINN_DISABLE_COPY_MOVE`.
- `LINN_Q_CREATE(CLASS)` adds `std::unique_ptr<CLASS##Private> d_ptr`, declares `explicit CLASS(CLASS##Private &)`, disables copying, and generates `d_func()`. `LINN_D_CREATE(CLASS)` adds the `CLASS *q_ptr` back-pointer and generates `q_func()`.
- `LINN_D(CLASS)` / `LINN_Q(CLASS)` bind local `CLASS##Private *const` pointers; `LINN_CONST_D` / `LINN_CONST_Q` bind `CLASS##Private const *const` pointers.
- Qt aliases `Q_Q_CREATE`, `Q_D_CREATE`, `Q_CONST_D`, `Q_CONST_Q` are available when Qt is detected.

```cpp
class WidgetPrivate;

class Widget {
  LINN_Q_CREATE(Widget)
public:
  explicit Widget();
};

class WidgetPrivate {
  LINN_D_CREATE(Widget)
public:
  int count = 0;
};

Widget::Widget() : d_ptr(std::make_unique<WidgetPrivate>())
{
  LINN_D(Widget);
  d->q_ptr = this;
}
```

### `LinnSingleton.h` (C++17)

`LINN_SINGLETON_CREATE(MODE_PAIR [, DESTROY_MODE])` injects the singleton API into a class body.

- Storage modes: `LSS_UNIQUE(CLASS)` (`std::unique_ptr`, `getInstance()` returns `CLASS *`), `LSS_SHARED(CLASS)` (`std::shared_ptr`, returns `std::shared_ptr<CLASS>`), `LSS_MEYERS(CLASS)` (function-local static, returns `CLASS &`; only with `LSS_NO_DESTROY`).
- The instance pointer and initialization flag are static members of the exported singleton class, so a DLL and its host EXE share one instance; a template-level static would be duplicated per module.
- Destroy modes: `LSS_NO_DESTROY` (default; no destroy API), `LSS_DESTROY_NOLOCK` (adds `destroyInstance()` / `isInstanceDestroyed()`; single-thread only), `LSS_DESTROY_LOCKED` (serialized get/destroy).
- One-time creation is thread-safe except in `LSS_DESTROY_NOLOCK`, which expects all calls on one thread. Destruction is one-way, and `getInstance()` returns null after `destroyInstance()`. `LSS_MEYERS` with a destroy mode degrades to `LSS_UNIQUE`.
- Define `LINN_SINGLETON_ENABLE_SHORT_MACROS` for `SINGLETON_CREATE`, `UNIQUE`, `SHARED`, `MEYERS`, `NO_DESTROY`, `DESTROY_NOLOCK`, `DESTROY_LOCKED`. Qt mode adds `Q_SINGLETON_CREATE` and `QSS_*`.

```cpp
class Foo {
  LINN_SINGLETON_CREATE(LSS_UNIQUE(Foo))
private:
  Foo() = default;
};

Foo *foo = Foo::getInstance();

class Bar {
  LINN_SINGLETON_CREATE(LSS_SHARED(Bar), LSS_DESTROY_LOCKED)
private:
  Bar() = default;
};

std::shared_ptr<Bar> bar = Bar::getInstance();
Bar::destroyInstance();
```

### `LinnProperty.h` (C++17)

Generates a private member plus setter/getter from strategy descriptors. Entry points:

| Macro | Use |
| --- | --- |
| `LINN_PROPERTY_CREATE(...)` | Inline member, setter, and getter. |
| `LINN_PROPERTY_CREATE_H(...)` | Setter/getter declarations in a header; the member comes from `_D`. |
| `LINN_PROPERTY_CREATE_CPP(CLASS, ...)` | Out-of-line setter/getter definitions; accesses the member through `d_func()`, so split mode requires PIMPL. |
| `LINN_PROPERTY_CREATE_D(TYPE, NAME[, DEFAULT])` | Private member definition for split mode, normally inside `CLASS##Private`; the only split form that accepts a default. |

Pre/post hooks belong in the `_CPP` descriptor; `_H` rejects them with a `static_assert`. A two-argument shortcut expands to the three-descriptor form (with a leading `CLASS` argument for `_CPP`):

```cpp
LINN_PROPERTY_CREATE_H(int, Count)
// equivalent to
LINN_PROPERTY_CREATE_H(LPS_MEMBER(int, Count), LPS_SETTER(int), LPS_GETTER(int))

LINN_PROPERTY_CREATE_H(LPS_SCREF(std::string), Name)
// equivalent to
LINN_PROPERTY_CREATE_H(LPS_MEMBER(std::string, Name),
                       LPS_SETTER(std::string const &),
                       LPS_GETTER(std::string))
```

`LPS_SCREF(TYPE)` expands to the pair `(TYPE, TYPE const &)`: member type and setter parameter type.

Strategies:

- `LPS_MEMBER(TYPE, NAME[, DEFAULT])`: member descriptor. `DEFAULT` is accepted by the inline forms (`LINN_PROPERTY_CREATE` / `Q_PROPERTY_CREATE`) only; `_H` / `_CPP` reject it with a `static_assert` and point to `_D`.
- `LPS_SETTER(PARAM_TYPE[, HOOK][, POST])`: 1 argument is the setter type; 2 arguments are the type plus a pre-contract or post action; 3 arguments are the type, pre-contract, and post action. A single unparenthesized post-action expression is wrapped automatically; use `LPS_POST_ACTION(...)` for multi-statement actions.
- `LPS_GETTER(TYPE)`: value getter; the wrapper is mandatory, a bare type is rejected.
- `LPS_GETTER_REF_QUALIFIED_OVERLOAD`: `TYPE const &` on lvalues and `TYPE` on rvalues.
- `LPS_PRE_CONTRACT(EXPR[, HANDLER])`: always-checked precondition; the default handler calls `linn_property_detail::contract_violation`.
- `LPS_PRE_CONTRACTD(EXPR[, HANDLER])`: checked only when `DEBUG` or `_DEBUG` is defined.
- `LPS_POST_ACTION(...)`: expression executed after assignment; comma-separated statements are allowed.

Accessor names use exactly one of `LINN_PROPERTY_ACCESSOR_PREFIX_CAMEL` (default), `_PASCAL`, or `_SNAKE`. Invalid configurations emit only a `static_assert`; no accessor or `_Pragma` expansion is produced.

Define `LINN_PROPERTY_ENABLE_SHORT_MACROS` for `MEMBER`, `SETTER`, `GETTER`, `GETTER_REF_QUALIFIED_OVERLOAD`, `PRE_CONTRACT`, `PRE_CONTRACTD`, `POST_ACTION`, `PROPERTY_CREATE`, `PROPERTY_CREATE_H`, `PROPERTY_CREATE_CPP`, and `PROPERTY_CREATE_D`.

Qt mode is enabled automatically when Qt is detected. It adds `Q_PROPERTY_CREATE`, `Q_PROPERTY_CREATE_H`, `Q_PROPERTY_CREATE_CPP`, and `Q_PROPERTY_CREATE_D`, which emit `Q_PROPERTY(... NOTIFY signalNameChanged)` plus the `signalNameChanged` signal declaration. The signal name follows the accessor prefix: `SignalNameChanged` with `LINN_PROPERTY_ACCESSOR_PREFIX_PASCAL`, or `signal_name_changed` with `_SNAKE`. `QPS_*` mirrors `LPS_*`, with `QPS_POST_ACTION_EMIT`, `QPS_POST_ACTION_UPDATE`, and `QPS_POST_ACTION_UPDATEMIT` as Qt-specific post actions. `QPS_SCREF(TYPE)` declares the NOTIFY signal without emitting it; `QPS_PAEMIT(TYPE)` is the by-value emitting counterpart. `QPS_SCREF_PAEMIT(TYPE)`, `QPS_SCREF_PAUPEMIT(TYPE)`, `QPS_SCREF_GOVLD_PAEMIT(TYPE)`, and `QPS_SCREF_GOVLD_PAUPEMIT(TYPE)` add emit or update+emit post actions; the `GOVLD` variants use a ref-qualified overload getter. In split mode pass the same shortcut to `_H` and `_CPP`: `_H` declares the accessor shape, while `_CPP` applies the post action.

Inline example:

```cpp
class Counter {
  LINN_PROPERTY_CREATE(LPS_MEMBER(int, Count, 0),
                       LPS_SETTER(int, LPS_PRE_CONTRACT(Count >= 0), LPS_POST_ACTION(this->notify())),
                       LPS_GETTER(int))
};
```

Split mode requires the owning class to be PIMPL-backed (`LINN_Q_CREATE` / `LINN_D_CREATE`): `_H` declares the accessors in the public class, `_D` defines the member in `CLASS##Private`, and `_CPP` reads and writes it through `d_func()`.

Split example:

```cpp
// header
class SamplePrivate;

class Sample {
  LINN_Q_CREATE(Sample)
public:
  Sample();
  ~Sample();

  LINN_PROPERTY_CREATE_H(LPS_MEMBER(int, Count), LPS_SETTER(int), LPS_GETTER(int))
};

class SamplePrivate {
  LINN_D_CREATE(Sample)
public:
  LINN_PROPERTY_CREATE_D(int, Count, 0)
};

// source
Sample::Sample() : d_ptr(std::make_unique<SamplePrivate>())
{
  LINN_D(Sample);
  d->q_ptr = this;
}

Sample::~Sample() = default;

LINN_PROPERTY_CREATE_CPP(Sample, LPS_MEMBER(int, Count),
                         LPS_SETTER(int, LPS_PRE_CONTRACT(Count >= 0)),
                         LPS_GETTER(int))
```

Qt example:

```cpp
class Counter : public QObject {
  Q_OBJECT

public:
  void update() noexcept {}

  Q_PROPERTY_CREATE(QPS_PAEMIT(QString), Title)
  Q_PROPERTY_CREATE(QPS_SCREF_PAEMIT(QString), Name)
  Q_PROPERTY_CREATE(QPS_SCREF_GOVLD_PAUPEMIT(QString), Label)
};
```

## Build, test, benchmark

```powershell
git submodule update --init --recursive
cmake --preset msvc_x64_debug  # see CMakeUserPresets.json / CMakePresets.json
cmake --build out/build/msvc_x64_debug
ctest --test-dir out/build/msvc_x64_debug --output-on-failure
```

Replace `msvc_x64_debug` with another configured preset as needed.

### vcpkg

Benchmarks need vcpkg packages for `benchmark`, `boost-unordered`, `boost-container`, `absl`, and `frozen`. Point CMake at the vcpkg toolchain in `CMakePresets.json` or `CMakeUserPresets.json` (recommended):

```json
"cacheVariables": {
  "CMAKE_TOOLCHAIN_FILE": {
    "type": "FILEPATH",
    "value": "E:/Development/vcpkg/scripts/buildsystems/vcpkg.cmake"
  }
}
```

`vcpkg.cmake` derives `VCPKG_ROOT` from this path and forces the cache value; a separate `VCPKG_ROOT` setting is not needed. The equivalent alternative is to set only `"VCPKG_ROOT": { "type": "PATH", "value": "E:/Development/vcpkg" }`. Do not set `VCPKG_TARGET_TRIPLET` manually: the project module selects `x64-windows-static-md` from `MSVC_RUNTIME_MODE=MD` (and follows other runtime/architecture settings). If `VCPKG_ROOT` is defined as an environment variable, use `$penv{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake` as the toolchain value.

Install the benchmark dependencies:

```powershell
E:\Development\vcpkg\vcpkg.exe install boost-unordered boost-container absl benchmark frozen --triplet x64-windows-static-md
```

After configuring, verify that CMake reports the root and both triplet paths:

```text
-- Vcpkg root: E:/Development/vcpkg
-- Vcpkg static path: E:/Development/vcpkg/installed/x64-windows-static-md
-- Vcpkg dynamic path: E:/Development/vcpkg/installed/x64-windows
```

Benchmarks (`benchmarks/`): `bench_radix_sort`, `bench_inlined_bitset`, `bench_int128`, `bench_hash`, `bench_minimal_perfect_hash`, `bench_hash_table`, and `bench_btree` (`bench_hash_table` links `Boost::unordered`, `absl::flat_hash_map`, `benchmark::benchmark` via vcpkg; `bench_btree` links `Boost::container` and `absl::btree`; `bench_minimal_perfect_hash` links the header-only `frozen` target; `bench_int128` also compares against a local MSVC-STL-style two-word baseline and adds native `__int128` / `absl::uint128` when available; `bench_hash` compares `stdex::hash` with `std::hash`). Benchmarks are skipped with a warning when vcpkg or Google Benchmark is unavailable; `bench_hash_table` alone is skipped when Boost/Abseil is missing, `bench_btree` alone is skipped when Boost.Container/Abseil is missing, and `bench_minimal_perfect_hash` alone is skipped when `frozen` is missing.

## Design references

- `int128.hpp`: algorithm and platform-dispatch structure follow MSVC STL `__msvc_int128.hpp` (word order, `_umul128` / `_addcarry_u64` / `_udiv128`, normalized Knuth 4.3.1D division).
- `hybrid_alloc.hpp`: threshold, marker-ahead-of-pointer dispatch, and size computation mirror Windows Kits 10 UCRT `ucrt/malloc.h` `_malloca` / `_freea` (`_ALLOCA_S_THRESHOLD`, `_MarkAllocaS`, `_MallocaComputeSize`).
- `hash.hpp`: algorithm and stripe/lane structure derived from Nicolas De Carli's RapidHash — https://github.com/Nicoshev/rapidhash/blob/master/rapidhash.h
- `random.hpp`: `splitmix64` follows Sebastiano Vigna's reference implementation — https://prng.di.unimi.it/splitmix64.c; `wyrand` follows Wang Yi's wyhash — https://github.com/wangyi-fudan/wyhash; `lehmer64` follows Daniel Lemire's testingRNG reference — https://github.com/lemire/testingRNG/blob/master/source/lehmer64.h
- `ptrhash.hpp`: pilot/eviction construction and query layout adapted from Ragnar Groot Koerkamp's PtrHash — https://github.com/RagnarGrootKoerkamp/ptrhash
- `fastmod.hpp`: API and multiplier method ported from Daniel Lemire's fastmod — https://github.com/lemire/fastmod/blob/master/include/fastmod.h — on top of the local `int128.hpp` primitives.
- `unordered_flat_map.hpp` / `unordered_flat_set.hpp` (+ `unordered_flat_detail/`): table layout, group metadata, and growth policy adapted from Boost.Unordered FoA (`boost/unordered/detail/foa/core.hpp`, `table.hpp`) — https://github.com/boostorg/unordered/tree/develop/include/boost/unordered — with key-extraction semantics following libc++ `__utility/try_key_extraction.h` — https://github.com/llvm/llvm-project/blob/main/libcxx/include/__utility/try_key_extraction.h
- `unordered_flat_map.hpp` / `minimal_perfect_hash_map.hpp`: `lookup` follows P3091R6 and returns `stdex::optional<T&>` (our P2988-equivalent `optional<T&>`), so it is always available.
- `fixed_string.hpp`: interface follows P3094R5 (`basic_fixed_string`); deviates by writing the null terminator explicitly instead of `charT data_[N+1] = {}` so the type stays trivial for `constexpr inplace_vector` use.
- `constant_wrapper.hpp`: interface and semantics follow P2781R9 (`std::constant_wrapper`); implemented as a C++20 backport in `stdex`.
- `functional.hpp`: `move_only_function` follows P0288R9, `copyable_function` follows P2548R6, and `function_ref` follows P0792R14/P3948/P3961; `function_traits` is a local support utility.
- `expected.hpp`: interface follows `std::expected` (P0323R12), with P3379R0 constrained equality and P3413R0 `value_or_else`.
- `optional.hpp`: interface follows C++17 `std::optional`, with P2988R12 `optional<T&>`, P3168R2 range support and P3413R0 `value_or_else`.
- `variant.hpp`: interface follows C++17 `std::variant`, with P0608R3 accepted-index construction and P2637R3 member `visit`.
- `inplace_vector.hpp`: interface follows P0843R14 (`std::inplace_vector`).
- `inlined_bitset.hpp`: public interface follows pinam45/dynamic_bitset (an implementation of the proposed `std::dynamic_bitset`) — https://github.com/pinam45/dynamic_bitset — only the API declarations were referenced; no implementation code was copied.
- `inlined_vector.hpp`: API surface follows `std::vector` / `std::inplace_vector` (P0843R14) conventions; it deviates by returning a reference from `push_back` (the inplace_vector form instead of `std::vector`'s `void`), exposing raw-pointer iterators even with fancy allocators, and using synth-three-way comparison so element types only need `<` for ordering.
- `scope.hpp`: interface follows Library Fundamentals TS v3 (P0052R10) — `scope_exit`, `scope_fail`, `scope_success`, `unique_resource`, `make_unique_resource_checked`; the exception-safe construction (dispose-on-failure), the move-if-nothrow-else-copy fallback, and the `init_guard` / `resource_holder` / `deleter_holder` staging are adapted from Boost.Scope (Andrey Semashev) — https://github.com/boostorg/scope
- `btree.hpp` and the B-tree facade headers: only a few design points (notably the leaf-budgeted fanout) were referenced from Abseil's `absl::btree_map` / `absl::btree_set` (`absl/container/internal/btree.h`, `btree_container.h`) — https://github.com/abseil/abseil-cpp/tree/master/absl/container — the implementation is otherwise independent, not a copy or port; B* sibling redistribution and the B*+ leaf layout are local additions.
- `sort.hpp` / `small_sort.hpp` / `heap_algorithms.hpp`: the introsort design (insertion sort + quicksort + heapsort) and its standard-library details follow the `std::sort` implementations of MSVC STL and LLVM libc++; the partition flow and branchless Lomuto partition follow Rust's `slice::sort_unstable` (ipnsort) — https://github.com/Voultapher/sort-research-rs/tree/main/ipnsort/src; the block partition follows pdqsort's block sort — https://github.com/orlp/pdqsort; the sorting networks in `small_sort.hpp` follow Bert Dobbelaere's collection — https://bertdobbelaere.github.io/network_sort.html
