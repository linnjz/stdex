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

#include <memory> // std::addressof

namespace stdex::containers_detail
{
/// @brief Addressable stand-in for `operator->` when the dereference result is a
/// value-type proxy.
///
/// The temporary proxy lives until the end of the full expression, which is all
/// `it->member` needs. Construction is private and reserved for `Friend`, so the
/// proxy can only be produced by the iterator that owns it.
template <class Friend, class Reference>
class arrow_proxy
{
  friend Friend;

public:
  constexpr Reference *operator->() noexcept { return std::addressof(ref_); }

  constexpr Reference const *operator->() const noexcept { return std::addressof(ref_); }

private:
  constexpr explicit arrow_proxy(Reference ref) noexcept
      : ref_ { ref }
  {
  }

  Reference ref_;
};
} // namespace stdex::containers_detail
