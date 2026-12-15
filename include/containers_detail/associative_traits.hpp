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

#include <iterator>    // std::iterator_traits, std::iter_value_t
#include <ranges>      // std::ranges::range_value_t
#include <tuple>       // std::tuple_element_t
#include <type_traits> // std::remove_const_t

namespace stdex::containers_detail
{
template <class Iter>
using guide_key_t = std::remove_const_t<std::tuple_element_t<0, typename std::iterator_traits<Iter>::value_type>>;
template <class Iter>
using guide_mapped_t = std::tuple_element_t<1, typename std::iterator_traits<Iter>::value_type>;
template <class Rng>
using range_key_t = std::remove_const_t<std::tuple_element_t<0, std::ranges::range_value_t<Rng>>>;
template <class Rng>
using range_mapped_t = std::tuple_element_t<1, std::ranges::range_value_t<Rng>>;

template <class Iter>
using iter_key_t = std::remove_const_t<std::tuple_element_t<0, std::iter_value_t<Iter>>>;
template <class Iter>
using iter_mapped_t = std::tuple_element_t<1, std::iter_value_t<Iter>>;
} // namespace stdex::containers_detail
