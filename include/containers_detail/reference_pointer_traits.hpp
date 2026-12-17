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

#include <type_traits> // std::is_reference_v, std::remove_reference_t

namespace stdex::containers_detail
{
/// @brief Reference-pointer traits: define `pointer` only when `Reference` is a
///        real reference.
///
/// Proxy-reference iterators (e.g. a flat map whose `reference` is a synthesized
/// pair) have no addressable `value_type` object to expose as a pointer, so the
/// false specialization deliberately defines no `pointer` member. C++20
/// `std::iterator_traits` falls back to `void` when the member is absent, while
/// code that probes `It::pointer` can still detect the proxy case. Inheriting
/// the empty specialization keeps qualified lookup working for the reference
/// case without adding to the iterator's size.
template <class Reference, bool = std::is_reference_v<Reference>>
struct reference_pointer_traits
{
  using pointer = std::remove_reference_t<Reference> *;
};

template <class Reference>
struct reference_pointer_traits<Reference, false>
{
};
} // namespace stdex::containers_detail
