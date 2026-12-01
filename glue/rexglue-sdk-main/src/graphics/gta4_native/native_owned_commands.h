#pragma once
#include <atomic>
#include <bit>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__PROSPERO__) || defined(__ORBIS__)
#include <rex/frame_stats.h>
#endif

namespace rex::graphics::gta4_native {
// Commands keep stable addresses, with only owning handles crossing queues.
// A fixed-size slab free list avoids libc++'s ad-hoc allocation list: small
// largest_required_pool_block settings on affected runtimes route command-sized
// allocations through that list, making FIFO retirement quadratic.
// The resource must outlive every Owner. Constructors and destructors execute
// outside its mutex; only free-list operations and occasional slab growth lock.
template <typename T>
class NativeCommandPool {
 public:
  static constexpr size_t kSlotsPerSlab = 64;
  struct Statistics {
    size_t slabs = 0;
    size_t live = 0;
    size_t free = 0;
    size_t reserved_bytes = 0;
  };
  struct Deleter {
    std::pmr::memory_resource* resource = nullptr;
    void operator()(T* value) const noexcept {
      if (!value) return;
      std::destroy_at(value);
      resource->deallocate(value, sizeof(T), alignof(T));
    }
  };
  using Owner = std::unique_ptr<T, Deleter>;

  // Recycling: retirement re-initializes a command in place (T::RecycleInPlace)
  // instead of destroying it, and Make() hands that object out as is. The
  // producer then neither constructs ~3 KB per command nor allocates buffers
  // the previous occupant already had.
  static constexpr bool kRecyclable = requires(T& value) { value.RecycleInPlace(); };
  void SetRecycling(bool enabled) { recycling_.store(enabled, std::memory_order_relaxed); }

  template <typename... Args>
  Owner Make(Args&&... args) {
    // Whether the slot holds a recycled command travels in its free-list
    // pointer: reading the slot's own flag (its last cache line, written by
    // the retiring thread) was a cold miss on every command.
    bool recycled_slot = false;
    Slot* slot = resource_.AllocateSlot(recycled_slot);
    void* storage = static_cast<void*>(slot->storage);
    if (recycled_slot) {
      // Ordered after the retiring thread's writes by the free-list mutex.
      T* recycled = std::launder(reinterpret_cast<T*>(slot->storage));
      if constexpr (sizeof...(Args) == 0) return Owner(recycled, Deleter{&resource_});
      std::destroy_at(recycled);
    }
    try {
      T* value = std::construct_at(static_cast<T*>(storage), std::forward<Args>(args)...);
      return Owner(value, Deleter{&resource_});
    } catch (...) {
      resource_.deallocate(storage, sizeof(T), alignof(T));
      throw;
    }
  }
  Statistics GetStatistics() const { return resource_.GetStatistics(); }
  // Allocating thread only (see FixedResource).
  const T* PeekNextRecycled() const { return resource_.PeekNextRecycled(); }
  void SetPrefetchLines(uint64_t lines) { resource_.SetPrefetchLines(lines); }

  // Retire one completed batch without taking the shared free-list mutex for
  // each command. Destructors keep their original order and run outside the
  // pool mutex; GPU ownership/retirement remains with the caller.
  template <typename Owners>
  void RetireBatch(Owners& owners) noexcept {
    Slot* first = nullptr;
    Slot* last = nullptr;
    size_t count = 0;
    for (auto& owner : owners) {
      if (!owner) continue;
      if (owner.get_deleter().resource != &resource_) {
        owner.reset();  // Preserve ownership even in a mixed-pool batch.
        continue;
      }
      T* object = owner.release();
      auto* slot = reinterpret_cast<Slot*>(object);
      bool recycled = false;
      if constexpr (kRecyclable) {
        if (recycling_.load(std::memory_order_relaxed)) {
          object->RecycleInPlace();
          recycled = true;
        } else {
          std::destroy_at(object);
        }
      } else {
        std::destroy_at(object);
      }
      slot->constructed = recycled;
      slot->next = first;
      first = slot;
      if (!last) last = slot;
      ++count;
    }
    if (first) resource_.ReturnList(first, last, count);
    owners.clear();
  }

 private:
  struct Slot {
    alignas(T) std::byte storage[sizeof(T)];
    Slot* next = nullptr;
    bool constructed = false;  // storage holds a recycled, default-state T.
  };
  static_assert(std::is_standard_layout_v<Slot> && offsetof(Slot, storage) == 0);
  struct Slab {
    Slab* next = nullptr;
    Slot slots[kSlotsPerSlab];
  };
  // Free-list entries: a slot pointer, low bit set when the slot holds a
  // recycled (constructed, default-state) T.
  static_assert(alignof(Slot) >= 2);
  static uintptr_t Entry(Slot* slot, bool constructed) {
    return reinterpret_cast<uintptr_t>(slot) | uintptr_t(constructed);
  }
  static Slot* EntrySlot(uintptr_t entry) { return reinterpret_cast<Slot*>(entry & ~uintptr_t(1)); }
  static bool EntryConstructed(uintptr_t entry) { return entry & 1; }

  class FixedResource final : public std::pmr::memory_resource {
   public:
    ~FixedResource() override {
      // Recycled objects still own (empty but allocated) buffers.
      for (uintptr_t entry : local_)
        if (EntryConstructed(entry))
          std::destroy_at(std::launder(reinterpret_cast<T*>(EntrySlot(entry)->storage)));
      for (uintptr_t entry : free_)
        if (EntryConstructed(entry))
          std::destroy_at(std::launder(reinterpret_cast<T*>(EntrySlot(entry)->storage)));
      live_ -= local_.size();  // Taken by the allocator cache, never handed out.
      local_cached_.store(0, std::memory_order_relaxed);
      // Destruction occurs after the render worker has joined and owners drain.
      assert(live_ == 0);
      for (Slab* slab = slabs_; slab;) {
        Slab* next = slab->next;
        delete slab;
        slab = next;
      }
    }
    // The retiring thread just wrote these links, so walking them here is
    // cache-hot; the allocator then never reads cold slot memory.
    void ReturnList(Slot* first, Slot* last, size_t count) {
      (void)last;
      std::lock_guard lock(mutex_);
      assert(count <= live_);
      for (Slot* slot = first; slot; slot = slot->next) free_.push_back(Entry(slot, slot->constructed));
      live_ -= count;
    }
    // The next free slot (fast uncontended local cache for the primary
    // producer, with mutex fallback when another thread allocates concurrently),
    // and whether it holds a recycled T, without touching the slot itself.
    Slot* AllocateSlot(bool& constructed) {
      if (!local_busy_.test_and_set(std::memory_order_acquire)) {
        if (local_.empty()) {
          std::lock_guard lock(mutex_);
          EnsureFreeAvailableLocked();
          local_.swap(free_);
          live_ += local_.size();  // Counted as live while cached; never returned uncached.
          local_cached_.store(local_.size(), std::memory_order_relaxed);
        }
        const uintptr_t entry = local_.back();
        local_.pop_back();
        local_cached_.store(local_.size(), std::memory_order_release);
        if (!local_.empty()) {
          const auto* next = reinterpret_cast<const char*>(EntrySlot(local_.back()));
          // [ps5/ps4 port] Only the lines the allocating thread uses, when told
          // which: fifty prefetches at once filled the core's miss buffers and
          // stalled here. On Jaguar (8 MABs), skip whole-slot write prefetches
          // when no selective mask is set and cap masked prefetches to 4 lines.
          const uint64_t lines = prefetch_lines_;
          if (lines) {
#if defined(__ORBIS__)
            uint32_t issued = 0;
            for (uint64_t mask = lines; mask && issued < 4; mask &= mask - 1, ++issued)
              __builtin_prefetch(next + 64 * std::countr_zero(mask), 1);
#else
            for (uint64_t mask = lines; mask; mask &= mask - 1)
              __builtin_prefetch(next + 64 * std::countr_zero(mask), 1);
#endif
          } else {
#if !defined(__ORBIS__)
            for (size_t offset = 0; offset < sizeof(Slot); offset += 64)
              __builtin_prefetch(next + offset, 1);
#else
            __builtin_prefetch(next, 1);
#endif
          }
        }
        local_busy_.clear(std::memory_order_release);
        constructed = EntryConstructed(entry);
        return EntrySlot(entry);
      }

      // Rare concurrent producer fallback: allocate directly from shared free_
      // under mutex_ without touching the primary thread's local_ vector.
      uintptr_t entry = 0;
      {
        std::lock_guard lock(mutex_);
        if (free_.empty()) {
          EnsureFreeAvailableLocked();
        }
        entry = free_.back();
        free_.pop_back();
        ++live_;
      }
      constructed = EntryConstructed(entry);
      return EntrySlot(entry);
    }
    // The object the next AllocateSlot returns, if it holds a recycled T
    // (allocating thread only); its lines were prefetched by the last call.
    const T* PeekNextRecycled() const {
      if (local_busy_.test_and_set(std::memory_order_acquire)) return nullptr;
      const T* result = nullptr;
      if (!local_.empty() && EntryConstructed(local_.back())) {
        result = std::launder(reinterpret_cast<const T*>(EntrySlot(local_.back())->storage));
      }
      local_busy_.clear(std::memory_order_release);
      return result;
    }
    void SetPrefetchLines(uint64_t lines) { prefetch_lines_ = lines; }
    Statistics GetStatistics() const {
      std::lock_guard lock(mutex_);
      const size_t cached = local_cached_.load(std::memory_order_acquire);
      const size_t active = live_ >= cached ? live_ - cached : 0;
      return {slab_count_, active, slab_count_ * kSlotsPerSlab - active,
              slab_count_ * sizeof(Slab)};
    }
   private:
    void EnsureFreeAvailableLocked() {
      if (!free_.empty()) return;
      // Nothing changes until allocation succeeds. Empty storage is not a T.
      Slab* slab = new Slab;
      slab->next = slabs_;
      slabs_ = slab;
      ++slab_count_;
      free_.reserve(free_.size() + kSlotsPerSlab);
      for (Slot& slot : slab->slots) free_.push_back(Entry(&slot, false));
    }
    void* do_allocate(size_t bytes, size_t alignment) override {
      if (bytes != sizeof(T) || alignment != alignof(T)) throw std::bad_alloc();
      bool constructed = false;
      Slot* slot = AllocateSlot(constructed);
      // Raw storage for a generic caller: a recycled T is destroyed first.
      if (constructed) std::destroy_at(std::launder(reinterpret_cast<T*>(slot->storage)));
      return static_cast<void*>(slot->storage);
    }
    void do_deallocate(void* value, size_t bytes, size_t alignment) override {
      assert(bytes == sizeof(T) && alignment == alignof(T));
      (void)bytes;
      (void)alignment;
      // storage is the first member; retiring a slot requires no owner search.
      auto* slot = reinterpret_cast<Slot*>(value);
      std::lock_guard lock(mutex_);
      assert(live_ != 0);
      free_.push_back(Entry(slot, false));
      --live_;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
      return this == &other;
    }
    mutable std::mutex mutex_;
    mutable std::atomic_flag local_busy_ = ATOMIC_FLAG_INIT;
    std::atomic<size_t> local_cached_{0};
    std::vector<uintptr_t> local_;  // Allocator-private free slots (Entry).
    std::vector<uintptr_t> free_;   // Shared, under mutex_.
    Slab* slabs_ = nullptr;
    size_t slab_count_ = 0;
    size_t live_ = 0;
    uint64_t prefetch_lines_ = 0;  // Allocating thread; 0 = every line.
  };
  FixedResource resource_;
  std::atomic<bool> recycling_{true};
};

// Forward iteration yields commands, never handles. Element addresses stay
// stable as the handle vector grows. Take is used only for queue/batch handoff;
// moved-from batch positions must not be visited again.
template <typename T, bool Queue = false>
class NativeOwnedCommands {
 public:
  using Owner = typename NativeCommandPool<T>::Owner;
 private:
  using Container = std::conditional_t<Queue, std::deque<Owner>, std::vector<Owner>>;
  Container values_;
  template <typename It, typename Value>
  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using reference = Value&;
    using pointer = Value*;
    Iterator() = default;
    explicit Iterator(It it) : it_(it) {}
    reference operator*() const { assert(*it_); return **it_; }
    pointer operator->() const { return &**this; }
    Iterator& operator++() { ++it_; return *this; }
    Iterator operator++(int) { auto old = *this; ++*this; return old; }
    bool operator==(const Iterator&) const = default;
   private:
    It it_{};
  };
 public:
  size_t size() const { return values_.size(); }
  bool empty() const { return values_.empty(); }
  size_t capacity() const requires (!Queue) { return values_.capacity(); }
  size_t handle_bytes() const {
    if constexpr (Queue) return values_.size() * sizeof(Owner);
    else return values_.capacity() * sizeof(Owner);
  }
  void reserve(size_t n) requires (!Queue) { values_.reserve(n); }
  void clear() { values_.clear(); }
  void clear(NativeCommandPool<T>& pool) { pool.RetireBatch(values_); }
  // Hands every owner to the caller, keeping this container's capacity.
  Container TakeAll() requires (!Queue) {
    Container taken;
    taken.swap(values_);
    values_.reserve(taken.size());
    return taken;
  }
  void swap(NativeOwnedCommands& other) noexcept { values_.swap(other.values_); }
  void push_back(Owner value) { assert(value); values_.push_back(std::move(value)); }
  Owner Take(size_t i) { assert(values_[i]); return std::move(values_[i]); }
  Owner TakeFront() requires Queue {
    auto value = Take(0); values_.pop_front(); return value;
  }
  T& operator[](size_t i) { assert(values_[i]); return *values_[i]; }
  const T& operator[](size_t i) const { assert(values_[i]); return *values_[i]; }
  T& front() { return (*this)[0]; }
  const T& front() const { return (*this)[0]; }
  T& back() { return (*this)[size() - 1]; }
  const T& back() const { return (*this)[size() - 1]; }
  auto begin() { return Iterator<typename Container::iterator,T>(values_.begin()); }
  auto end() { return Iterator<typename Container::iterator,T>(values_.end()); }
  auto begin() const { return Iterator<typename Container::const_iterator,const T>(values_.begin()); }
  auto end() const { return Iterator<typename Container::const_iterator,const T>(values_.end()); }
};
// Destroys retired command batches on a background thread. Command teardown
// (dozens of shared_ptr releases and vector frees per draw) was a measurable
// slice of the single render worker on phone CPUs. Commands own no GPU
// objects, and the pool's free list is mutex-protected, so only the timing of
// the release moves; reclamation that needs use_count() == 1 simply waits a
// little longer. Declare after the pool: it drains before the pool dies.
template <typename T>
class NativeCommandRetirer {
 public:
  using Batch = std::vector<typename NativeCommandPool<T>::Owner>;
  explicit NativeCommandRetirer(NativeCommandPool<T>& pool) : pool_(pool) {
    thread_ = std::thread([this] { Run(); });
  }
  ~NativeCommandRetirer() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    condition_.notify_one();
    thread_.join();
  }
  NativeCommandRetirer(const NativeCommandRetirer&) = delete;
  NativeCommandRetirer& operator=(const NativeCommandRetirer&) = delete;
  void Retire(Batch&& batch) {
    if (batch.empty()) return;
    {
      std::lock_guard lock(mutex_);
      pending_.push_back(std::move(batch));
    }
    condition_.notify_one();
  }

 private:
  void Run() {
    std::unique_lock lock(mutex_);
#if defined(__PROSPERO__) || defined(__ORBIS__)
    uint64_t applied_mask = 0;
    bool applied_once = false, applied_main_core = false;
#endif
    for (;;) {
      condition_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
      if (pending_.empty()) return;  // stopping and drained
      Batch batch = std::move(pending_.front());
      pending_.pop_front();
      lock.unlock();
#if defined(__PROSPERO__) || defined(__ORBIS__)
      // [ps5/ps4 port] Recycling writes every command the game's render thread
      // fills next: with Renderer Threads on Together, on the same cluster.
      // (and around the main thread's own core, when Compare turns it off or on)
      if (const uint64_t mask = rex::frame_stats::g_renderer_cpu_mask.load(std::memory_order_relaxed);
          mask != applied_mask || !applied_once ||
          rex::frame_stats::g_main_core.load(std::memory_order_relaxed) != applied_main_core) {
        applied_once = true;
        applied_mask = mask;
        applied_main_core = rex::frame_stats::g_main_core.load(std::memory_order_relaxed);
        rex::frame_stats::KeepRendererThreadOnItsCpus();
      }
#endif
      pool_.RetireBatch(batch);
      lock.lock();
    }
  }
  NativeCommandPool<T>& pool_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<Batch> pending_;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace rex::graphics::gta4_native
