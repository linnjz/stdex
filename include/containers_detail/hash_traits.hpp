/*
 * Copyright (c) 2026 LinnJz
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <concepts>    // std::convertible_to, std::invocable
#include <cstddef>     // std::size_t
#include <type_traits> // std::invoke_result_t, std::is_convertible_v

namespace stdex::containers_detail
{
template <class Alloc>
concept is_allocator = requires (Alloc &alloc) {
  typename Alloc::value_type;
  alloc.deallocate(alloc.allocate(std::size_t { 1 }), std::size_t { 1 });
};

template <class T>
inline constexpr bool has_is_transparent = requires { typename T::is_transparent; };

template <class Hasher, class KeyEqual>
concept transparent_hash_equal = has_is_transparent<Hasher> && has_is_transparent<KeyEqual>;

template <class KeyType, class Iter, class ConstIter>
concept not_iterator_convertible = !std::is_convertible_v<KeyType, Iter> && !std::is_convertible_v<KeyType, ConstIter>;

template <class Hasher, class Key, class Result = std::size_t>
concept is_hasher_for = std::invocable<Hasher const &, Key const &> &&
                        std::convertible_to<std::invoke_result_t<Hasher const &, Key const &>, Result>;
} // namespace stdex::containers_detail
