// Small persistent thread pool for the reference: parallel_for over [0, n) with dynamic chunking.
// The calling thread takes part, so a pool of 1 runs inline. Not re-entrant (one parallel_for at a time).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rue::ref {

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads) : n_(n_threads < 1 ? 1 : n_threads) {
    for (int i = 1; i < n_; ++i) workers_.emplace_back([this] { loop_(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_; }

  // fn(begin, end) is called with disjoint ranges covering [0, n); chunk = granularity of work distribution.
  void parallel_for(size_t n, size_t chunk, const std::function<void(size_t, size_t)>& fn) {
    if (n == 0) return;
    if (n_ == 1 || n <= chunk) {
      fn(0, n);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(m_);
      fn_ = &fn;
      n_items_ = n;
      chunk_ = chunk < 1 ? 1 : chunk;
      next_.store(0, std::memory_order_relaxed);
      active_ = n_ - 1;
      ++gen_;
    }
    cv_.notify_all();
    run_();
    std::unique_lock<std::mutex> lk(m_);
    done_cv_.wait(lk, [this] { return active_ == 0; });
  }

 private:
  void run_() {
    const auto& fn = *fn_;
    for (;;) {
      size_t b = next_.fetch_add(chunk_, std::memory_order_relaxed);
      if (b >= n_items_) break;
      size_t e = b + chunk_;
      if (e > n_items_) e = n_items_;
      fn(b, e);
    }
  }
  void loop_() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
      }
      run_();
      {
        std::lock_guard<std::mutex> lk(m_);
        if (--active_ == 0) done_cv_.notify_all();
      }
    }
  }

  int n_;
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  const std::function<void(size_t, size_t)>* fn_ = nullptr;
  size_t n_items_ = 0, chunk_ = 1;
  std::atomic<size_t> next_{0};
  int active_ = 0;
};

}  // namespace rue::ref
