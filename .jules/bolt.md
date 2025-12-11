## 2024-05-22 - Optimize Data Loading and Vectorization

**Learning:** Python loops for data windowing are significantly slower and less readable than `numpy` vectorized operations like `sliding_window_view`. Also, reading the same file twice is a common anti-pattern in quick scripts that should be refactored for performance and memory efficiency.

**Action:** Whenever identifying `for` loops used for creating sliding windows (time series data), replace them with `numpy.lib.stride_tricks.sliding_window_view` or similar vectorized operations. Consolidate file reads.
