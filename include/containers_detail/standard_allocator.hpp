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

#include <concepts>    // std::same_as, std::copy_constructible, std::equality_comparable,
                       // std::default_initializable
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <memory>      // std::allocator_traits, std::to_address
#include <type_traits> // std::declval
#include <utility>     // std::declval

namespace stdex
{
/**
 * @brief Constrains `T` to behave like a standard-conforming allocator through
 *        `std::allocator_traits`.
 *
 * @details
 * This concept requires `T` to name its own `value_type` member, and probes
 * the remaining allocator-associated types and operations through
 * `std::allocator_traits`. It accepts classic allocators (which define
 * `pointer`, `size_type`, etc.) but deliberately does not accept pointer-free
 * allocators that rely on `allocator_traits` to supply `value_type`.
 *
 * The extra requirements on `pointer` (default-initializable and comparable
 * with a default-constructed `pointer`) exist because the container
 * compare an allocation result against `pointer {}` to detect ownership
 * transfer; without them a fancy-pointer allocator would pass the concept
 * here but fail later in guard construction.
 *
 * @tparam T Allocator type to probe.
 */
template <class T>
concept standard_allocator =
    std::copy_constructible<T> &&
    std::equality_comparable<T> &&
    requires {
      typename T::value_type;

      typename std::allocator_traits<T>::value_type;
      typename std::allocator_traits<T>::pointer;
      typename std::allocator_traits<T>::const_pointer;
      typename std::allocator_traits<T>::void_pointer;
      typename std::allocator_traits<T>::const_void_pointer;
      typename std::allocator_traits<T>::size_type;
      typename std::allocator_traits<T>::difference_type;

      typename std::allocator_traits<T>::template rebind_alloc<int>;
      typename std::allocator_traits<T>::template rebind_traits<int>;

      typename std::allocator_traits<T>::propagate_on_container_copy_assignment;
      typename std::allocator_traits<T>::propagate_on_container_move_assignment;
      typename std::allocator_traits<T>::propagate_on_container_swap;
      typename std::allocator_traits<T>::is_always_equal;

      { std::allocator_traits<T>::allocate(
          std::declval<T &>(),
          std::declval<typename std::allocator_traits<T>::size_type>()) }
      -> std::same_as<typename std::allocator_traits<T>::pointer>;

      { std::allocator_traits<T>::deallocate(
          std::declval<T &>(),
          std::declval<typename std::allocator_traits<T>::pointer>(),
          std::declval<typename std::allocator_traits<T>::size_type>()) }
      -> std::same_as<void>;

      { std::to_address(std::declval<typename std::allocator_traits<T>::pointer>()) }
      -> std::same_as<typename std::allocator_traits<T>::value_type *>;
    } &&
    std::default_initializable<typename std::allocator_traits<T>::pointer> &&
    requires {
      {
        std::declval<typename std::allocator_traits<T>::pointer>() ==
            typename std::allocator_traits<T>::pointer {}
      } -> std::same_as<bool>;
    };

template <class T>
inline constexpr bool standard_allocator_v = standard_allocator<T>;
} // namespace stdex
