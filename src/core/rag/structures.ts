/**
 * Fixed-capacity binary min-heap for Top-K selection.
 * Time complexity: O(N log K) for N insertions vs O(N log N) full sort.
 * Space complexity: O(K) auxiliary memory instead of O(N).
 */
export class TopKMinHeap<T> {
  private readonly items: T[] = [];
  private readonly capacity: number;
  private readonly scoreOf: (item: T) => number;

  constructor(capacity: number, scoreOf: (item: T) => number) {
    this.capacity = Math.max(0, capacity);
    this.scoreOf = scoreOf;
  }

  get size(): number {
    return this.items.length;
  }

  peekScore(): number {
    return this.items.length > 0 ? this.scoreOf(this.items[0]) : -Infinity;
  }

  push(item: T): void {
    if (this.capacity === 0) return;

    if (this.items.length < this.capacity) {
      this.items.push(item);
      this.siftUp(this.items.length - 1);
      return;
    }

    // Heap is full: only replace root if incoming item beats the current K-th minimum
    if (this.scoreOf(item) > this.scoreOf(this.items[0])) {
      this.items[0] = item;
      this.siftDown(0);
    }
  }

  /**
   * Returns elements sorted in descending score order in O(K log K).
   */
  toSortedDescending(): T[] {
    return this.items.slice().sort((a, b) => this.scoreOf(b) - this.scoreOf(a));
  }

  private siftUp(index: number): void {
    let idx = index;
    const item = this.items[idx];
    const itemScore = this.scoreOf(item);

    while (idx > 0) {
      const parentIdx = (idx - 1) >>> 1;
      const parent = this.items[parentIdx];
      if (this.scoreOf(parent) <= itemScore) break;
      this.items[idx] = parent;
      idx = parentIdx;
    }

    this.items[idx] = item;
  }

  private siftDown(index: number): void {
    let idx = index;
    const len = this.items.length;
    const item = this.items[idx];
    const itemScore = this.scoreOf(item);

    while (true) {
      const leftIdx = (idx << 1) + 1;
      if (leftIdx >= len) break;

      const rightIdx = leftIdx + 1;
      let smallestIdx = leftIdx;
      let smallestScore = this.scoreOf(this.items[leftIdx]);

      if (rightIdx < len) {
        const rightScore = this.scoreOf(this.items[rightIdx]);
        if (rightScore < smallestScore) {
          smallestIdx = rightIdx;
          smallestScore = rightScore;
        }
      }

      if (itemScore <= smallestScore) break;

      this.items[idx] = this.items[smallestIdx];
      idx = smallestIdx;
    }

    this.items[idx] = item;
  }
}

interface CacheEntry<V> {
  value: V;
  expiresAt: number;
}

/**
 * Bounded O(1) LRU cache backed by ES Map insertion order.
 * Guarantees O(1) lookup, insertion, eviction, and O(maxEntries) space complexity.
 */
export class LruCache<K, V> {
  private readonly store = new Map<K, CacheEntry<V>>();
  private readonly maxEntries: number;
  private readonly ttlMs: number;

  constructor(maxEntries: number, ttlMs = 10 * 60 * 1000) {
    this.maxEntries = Math.max(1, maxEntries);
    this.ttlMs = ttlMs;
  }

  get size(): number {
    return this.store.size;
  }

  get(key: K): V | undefined {
    const entry = this.store.get(key);
    if (!entry) return undefined;

    if (Date.now() > entry.expiresAt) {
      this.store.delete(key);
      return undefined;
    }

    // Refresh recency in O(1)
    this.store.delete(key);
    this.store.set(key, entry);
    return entry.value;
  }

  set(key: K, value: V): void {
    if (this.store.has(key)) {
      this.store.delete(key);
    } else if (this.store.size >= this.maxEntries) {
      const oldestKey = this.store.keys().next().value;
      if (oldestKey !== undefined) {
        this.store.delete(oldestKey);
      }
    }

    this.store.set(key, {
      value,
      expiresAt: Date.now() + this.ttlMs,
    });
  }

  delete(key: K): boolean {
    return this.store.delete(key);
  }

  clear(): void {
    this.store.clear();
  }
}
