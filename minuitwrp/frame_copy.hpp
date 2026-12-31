/*
 * Copyright (C) 2026 AERA Recovery Project contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace minuitwrp {

// Copies complete 32-bit frames into a surface of the same or another size.
// Pixels are B, G, R, X in memory. Pixelflinger needs several times longer for
// the same work because it samples and converts every pixel separately.
class FrameCopier {
 public:
  // Strides are in bytes. The source's X bytes may hold anything; the target's
  // are always opaque. swap_red_blue writes R, G, B, X instead.
  bool Copy(const uint8_t *source, int source_width, int source_height,
            size_t source_stride, uint8_t *target, int target_width,
            int target_height, size_t target_stride, bool swap_red_blue) {
    if (source == nullptr || target == nullptr || source_width <= 0 ||
        source_height <= 0 || target_width <= 0 || target_height <= 0 ||
        source_stride < static_cast<size_t>(source_width) * 4 ||
        target_stride < static_cast<size_t>(target_width) * 4)
      return false;

    if (source_width == target_width && source_height == target_height) {
      for (int y = 0; y < target_height; ++y) {
        auto *out = reinterpret_cast<uint32_t *>(target + y * target_stride);
        FinishRow(reinterpret_cast<const uint32_t *>(source + y * source_stride),
                  out, target_width, swap_red_blue);
      }
      return true;
    }

    PrepareColumns(source_width, target_width);
    for (auto &row : rows_) row.resize(target_width);
    blended_.resize(target_width);
    int cached[2] = {-1, -1};
    for (int y = 0; y < target_height; ++y) {
      const Position position = Map(y, source_height, target_height);
      // Consecutive target rows mostly share their source rows, so each source
      // row is stretched only once. The row's lowest bit selects its cache slot.
      const int wanted[2] = {position.index,
                             std::min(position.index + 1, source_height - 1)};
      for (const int row : wanted) {
        if (cached[row & 1] == row) continue;
        StretchRow(reinterpret_cast<const uint32_t *>(source + row * source_stride),
                   rows_[row & 1].data());
        cached[row & 1] = row;
      }
      const uint32_t *row = rows_[wanted[0] & 1].data();
      if (position.weight != 0) {
        BlendRows(row, rows_[wanted[1] & 1].data(), position.weight,
                  blended_.data(), target_width);
        row = blended_.data();
      }
      FinishRow(row, reinterpret_cast<uint32_t *>(target + y * target_stride),
                target_width, swap_red_blue);
    }
    return true;
  }

 private:
  struct Position {
    int index;
    int weight;  // Share of the following pixel, 0..127 out of 128.
  };

  static Position Map(int target, int source_size, int target_size) {
    // Align pixel centres so that the picture isn't shifted by the scaling.
    const int64_t position =
        ((2 * static_cast<int64_t>(target) + 1) * source_size * 128 /
         target_size - 128) / 2;
    const int64_t last = static_cast<int64_t>(source_size - 1) * 128;
    const int64_t clamped = std::clamp<int64_t>(position, 0, last);
    return {static_cast<int>(clamped >> 7), static_cast<int>(clamped & 127)};
  }

  void PrepareColumns(int source_width, int target_width) {
    if (columns_source_ == source_width && columns_target_ == target_width)
      return;
    columns_source_ = source_width;
    columns_target_ = target_width;
    columns_.resize(target_width);
    for (int x = 0; x < target_width; ++x) {
      const Position position = Map(x, source_width, target_width);
      // Read the pair before the last pixel instead of past the end of the row.
      columns_[x] = position.index + 1 < source_width || source_width == 1
          ? Column{position.index, static_cast<uint8_t>(position.weight)}
          : Column{position.index - 1, 128};
    }
  }

  void StretchRow(const uint32_t *source, uint32_t *target) const {
    if (columns_source_ == 1) {
      std::fill_n(target, columns_target_, source[0]);
      return;
    }
    int x = 0;
#if defined(__aarch64__)
    for (; x + 2 <= columns_target_; x += 2) {
      const Column &a = columns_[x], &b = columns_[x + 1];
      const uint8x8_t first = vreinterpret_u8_u32(vld1_u32(source + a.index));
      const uint8x8_t second = vreinterpret_u8_u32(vld1_u32(source + b.index));
      const uint32x2_t pair_a = vreinterpret_u32_u8(first);
      const uint32x2_t pair_b = vreinterpret_u32_u8(second);
      const uint8x8_t left = vreinterpret_u8_u32(vtrn1_u32(pair_a, pair_b));
      const uint8x8_t right = vreinterpret_u8_u32(vtrn2_u32(pair_a, pair_b));
      const uint8x8_t weight = vext_u8(vdup_n_u8(a.weight), vdup_n_u8(b.weight), 4);
      const uint16x8_t sum = vmlal_u8(
          vmull_u8(left, vsub_u8(vdup_n_u8(128), weight)), right, weight);
      vst1_u32(target + x, vreinterpret_u32_u8(vrshrn_n_u16(sum, 7)));
    }
#endif
    for (; x < columns_target_; ++x) {
      const Column &column = columns_[x];
      target[x] = Blend(source[column.index], source[column.index + 1],
                        column.weight);
    }
  }

  static void BlendRows(const uint32_t *upper, const uint32_t *lower, int weight,
                        uint32_t *target, int width) {
    int x = 0;
#if defined(__aarch64__)
    const uint8x16_t low = vdupq_n_u8(static_cast<uint8_t>(weight));
    const uint8x16_t high = vdupq_n_u8(static_cast<uint8_t>(128 - weight));
    for (; x + 4 <= width; x += 4) {
      const uint8x16_t a = vreinterpretq_u8_u32(vld1q_u32(upper + x));
      const uint8x16_t b = vreinterpretq_u8_u32(vld1q_u32(lower + x));
      const uint16x8_t first = vmlal_u8(
          vmull_u8(vget_low_u8(a), vget_low_u8(high)), vget_low_u8(b), vget_low_u8(low));
      const uint16x8_t second = vmlal_high_u8(vmull_high_u8(a, high), b, low);
      vst1q_u32(target + x, vreinterpretq_u32_u8(
          vrshrn_high_n_u16(vrshrn_n_u16(first, 7), second, 7)));
    }
#endif
    for (; x < width; ++x) target[x] = Blend(upper[x], lower[x], weight);
  }

  static uint32_t Blend(uint32_t a, uint32_t b, uint32_t weight) {
    // Two channels at a time; each product fits into its 16-bit half.
    const uint32_t other = 128 - weight;
    const uint32_t even = ((a & 0x00ff00ff) * other + (b & 0x00ff00ff) * weight +
                           0x00400040) >> 7;
    const uint32_t odd = ((a >> 8 & 0x00ff00ff) * other +
                          (b >> 8 & 0x00ff00ff) * weight + 0x00400040) >> 7;
    return (even & 0x00ff00ff) | (odd & 0x00ff00ff) << 8;
  }

  static void FinishRow(const uint32_t *source, uint32_t *target, int width,
                        bool swap_red_blue) {
    if (!swap_red_blue) {
      for (int x = 0; x < width; ++x) target[x] = source[x] | 0xff000000;
      return;
    }
    for (int x = 0; x < width; ++x) {
      const uint32_t pixel = source[x];
      target[x] = 0xff000000 | (pixel & 0x0000ff00) | (pixel & 0xff) << 16 |
                  (pixel >> 16 & 0xff);
    }
  }

  struct Column {
    int32_t index;
    uint8_t weight;  // 0..128
  };
  std::vector<Column> columns_;
  std::vector<uint32_t> rows_[2];
  std::vector<uint32_t> blended_;
  int columns_source_ = 0;
  int columns_target_ = 0;
};

}  // namespace minuitwrp
