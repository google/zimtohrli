// Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "benchmark/benchmark.h"
#include "gtest/gtest.h"
#include "zimt/zimtohrli.h"

namespace zimtohrli {

namespace {

TEST(DTW, DTWTest) {
  Spectrogram spec_a(10, 1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  Spectrogram spec_b(10, 1, {0, 1, 2, 3, 3, 4, 5, 6, 8, 9});

  const std::vector<std::pair<size_t, size_t>> got_dtw = DTW(spec_a, spec_b);
  const std::vector<std::pair<size_t, size_t>> expected_dtw = {
      {0, 0}, {1, 1}, {2, 2}, {3, 3}, {3, 4}, {4, 5},
      {5, 6}, {6, 7}, {7, 8}, {8, 8}, {9, 9}};
  EXPECT_EQ(got_dtw, expected_dtw);
}

// Must match kMul00 in DTW.
constexpr double kSyncMul = 0.90394786214451761;

// With values limited to 0 and 1 the cost of a cell is 0 or 1.
double CellCost(const Spectrogram& a, const Spectrogram& b, size_t step_a,
                size_t step_b) {
  return a[step_a][0] == b[step_b][0] ? 0.0 : 1.0;
}

// The cheapest cost of getting from a cell to the last cell, by trying all
// paths.
double CheapestCost(const Spectrogram& a, const Spectrogram& b, size_t step_a,
                    size_t step_b) {
  if (step_a + 1 == a.num_steps && step_b + 1 == b.num_steps) return 0.0;
  double best = std::numeric_limits<double>::max();
  if (step_a + 1 < a.num_steps && step_b + 1 < b.num_steps) {
    best = kSyncMul * CellCost(a, b, step_a + 1, step_b + 1) +
           CheapestCost(a, b, step_a + 1, step_b + 1);
  }
  // DTW always leaves the first cell in sync.
  if (step_a == 0 && step_b == 0) return best;
  if (step_a + 1 < a.num_steps) {
    best = std::min(best, CellCost(a, b, step_a + 1, step_b) +
                              CheapestCost(a, b, step_a + 1, step_b));
  }
  if (step_b + 1 < b.num_steps) {
    best = std::min(best, CellCost(a, b, step_a, step_b + 1) +
                              CheapestCost(a, b, step_a, step_b + 1));
  }
  return best;
}

TEST(DTW, PathIsOptimalForAllShortBinarySignals) {
  constexpr size_t kStepsA = 6;
  constexpr size_t kStepsB = 5;
  for (size_t bits = 0; bits < (size_t{1} << (kStepsA + kStepsB)); ++bits) {
    Spectrogram a(kStepsA, 1);
    Spectrogram b(kStepsB, 1);
    for (size_t i = 0; i < kStepsA; ++i) a[i][0] = (bits >> i) & 1;
    for (size_t i = 0; i < kStepsB; ++i) b[i][0] = (bits >> (kStepsA + i)) & 1;

    const std::vector<std::pair<size_t, size_t>> path = DTW(a, b);
    ASSERT_EQ(path.front(), (std::pair<size_t, size_t>{0, 0}));
    ASSERT_EQ(path.back(),
              (std::pair<size_t, size_t>{kStepsA - 1, kStepsB - 1}));
    double cost = 0.0;
    for (size_t i = 1; i < path.size(); ++i) {
      const size_t delta_a = path[i].first - path[i - 1].first;
      const size_t delta_b = path[i].second - path[i - 1].second;
      ASSERT_LE(delta_a, 1);
      ASSERT_LE(delta_b, 1);
      ASSERT_GE(delta_a + delta_b, 1);
      cost += (delta_a + delta_b == 2 ? kSyncMul : 1.0) *
              CellCost(a, b, path[i].first, path[i].second);
    }
    ASSERT_NEAR(cost, CheapestCost(a, b, 0, 0), 1e-9) << "bits " << bits;
  }
}

TEST(DTW, HandlesEmptyAndSingleStepSpectrograms) {
  const std::vector<std::pair<size_t, size_t>> origin = {{0, 0}};
  EXPECT_TRUE(DTW(Spectrogram(0, 1), Spectrogram(3, 1)).empty());
  EXPECT_TRUE(DTW(Spectrogram(3, 1), Spectrogram(0, 1)).empty());
  EXPECT_EQ(DTW(Spectrogram(1, 1, {0}), Spectrogram(1, 1, {0})), origin);
  EXPECT_EQ(DTW(Spectrogram(1, 1, {0}), Spectrogram(3, 1, {0, 1, 2})), origin);
}

void BM_DTW(benchmark::State& state) {
  Spectrogram spec_a(state.range(0), 1024);
  Spectrogram spec_b(state.range(0), 1024);
  for (size_t step_index = 0; step_index < spec_a.num_steps; ++step_index) {
    for (size_t channel_index = 0; channel_index < spec_a.num_dims;
         ++channel_index) {
      spec_a[step_index][channel_index] = 1.0;
    }
  }

  for (auto s : state) {
    DTW(spec_a, spec_b);
  }
  state.SetItemsProcessed(state.range(0) * state.iterations());
}
BENCHMARK_RANGE(BM_DTW, 100, 5000);

}  // namespace

}  // namespace zimtohrli
