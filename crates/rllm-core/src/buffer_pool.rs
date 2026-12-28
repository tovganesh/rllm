//! Reuse of the memory behind short-lived CPU tensors.
//!
//! Every step of a forward pass allocates its output and frees it a step later. For
//! large buffers the system allocator returns the pages to the operating system each
//! time, so the next step has to map (and page-fault) fresh ones; on Windows that took
//! 10–20% of a prompt. The pool keeps freed buffers instead, up to a fixed total.

use crate::storage::{AlignedChunk, CPU_STORAGE_ALIGN};
use std::sync::{Mutex, PoisonError};

/// Smaller buffers go to the system allocator, which already reuses them.
const MIN_BYTES: usize = 64 * 1024;
/// Larger buffers are not kept (KV caches, dense weights).
const MAX_BYTES: usize = 32 * 1024 * 1024;
/// Most memory the pool holds on to while it is unused.
const MAX_TOTAL_BYTES: usize = 128 * 1024 * 1024;

static POOL: Pool = Pool::new();

/// Zeroed buffer of `chunks` chunks, from the pool when it has a fitting one.
pub(crate) fn take_zeroed(chunks: usize) -> Vec<AlignedChunk> {
    POOL.take_zeroed(chunks)
}

/// Hands a buffer that is no longer used to the pool.
pub(crate) fn give(buf: Vec<AlignedChunk>) {
    POOL.give(buf)
}

fn bytes(buf: &Vec<AlignedChunk>) -> usize {
    buf.capacity() * CPU_STORAGE_ALIGN
}

struct Pool {
    /// Unused buffers, the longest unused first.
    free: Mutex<Vec<Vec<AlignedChunk>>>,
}

impl Pool {
    const fn new() -> Self {
        Self {
            free: Mutex::new(Vec::new()),
        }
    }

    fn take_zeroed(&self, chunks: usize) -> Vec<AlignedChunk> {
        let mut buf = self.take(chunks).unwrap_or_default();
        // Within the capacity of a reused buffer, so this only writes.
        buf.clear();
        buf.resize(chunks, AlignedChunk::ZERO);
        buf
    }

    /// Smallest unused buffer that holds `chunks` and is at most twice as large.
    fn take(&self, chunks: usize) -> Option<Vec<AlignedChunk>> {
        if !(MIN_BYTES..=MAX_BYTES).contains(&(chunks * CPU_STORAGE_ALIGN)) {
            return None;
        }
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        let (i, _) = free
            .iter()
            .enumerate()
            .filter(|(_, b)| (chunks..=2 * chunks).contains(&b.capacity()))
            .min_by_key(|(_, b)| b.capacity())?;
        Some(free.remove(i))
    }

    /// Keeps `buf`, giving up the longest unused buffers when the total gets too large.
    fn give(&self, buf: Vec<AlignedChunk>) {
        if !(MIN_BYTES..=MAX_BYTES).contains(&bytes(&buf)) {
            return;
        }
        let evicted: Vec<_> = {
            let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
            free.push(buf);
            let mut total: usize = free.iter().map(bytes).sum();
            let mut n = 0;
            while total > MAX_TOTAL_BYTES {
                total -= bytes(&free[n]);
                n += 1;
            }
            free.drain(..n).collect()
        };
        // Freed here, after the lock is released.
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: usize = MIN_BYTES / CPU_STORAGE_ALIGN;
    const MAX: usize = MAX_BYTES / CPU_STORAGE_ALIGN;

    fn dirty(chunks: usize) -> Vec<AlignedChunk> {
        vec![AlignedChunk([0xAB; CPU_STORAGE_ALIGN]); chunks]
    }

    fn held(p: &Pool) -> Vec<usize> {
        p.free.lock().unwrap().iter().map(|b| b.capacity()).collect()
    }

    #[test]
    fn reuses_the_memory_and_zeroes_it() {
        let p = Pool::new();
        let buf = dirty(2 * MIN);
        let ptr = buf.as_ptr();
        p.give(buf);
        // A shorter request, so that stale length would show too.
        let again = p.take_zeroed(2 * MIN - 1);
        assert_eq!(again.as_ptr(), ptr);
        assert_eq!(again.len(), 2 * MIN - 1);
        assert!(again.iter().all(|c| c.0 == [0; CPU_STORAGE_ALIGN]));
        assert!(held(&p).is_empty());
        // Taken: the next request gets other memory.
        let other = p.take_zeroed(2 * MIN);
        assert_ne!(other.as_ptr(), ptr);
    }

    #[test]
    fn picks_the_best_fit_and_wastes_at_most_half() {
        let p = Pool::new();
        for n in [8 * MIN, 3 * MIN, 5 * MIN, 2 * MIN] {
            p.give(dirty(n));
        }
        assert_eq!(p.take_zeroed(3 * MIN - 1).capacity(), 3 * MIN);
        assert_eq!(p.take_zeroed(3 * MIN).capacity(), 5 * MIN);
        // Only 8 and 2 are left: too large and too small.
        assert_eq!(p.take_zeroed(3 * MIN).capacity(), 3 * MIN);
        assert_eq!(held(&p), [8 * MIN, 2 * MIN]);
    }

    #[test]
    fn keeps_only_buffers_in_the_size_range() {
        let p = Pool::new();
        for n in [0, 1, MIN - 1, MAX + 1] {
            p.give(dirty(n));
        }
        assert!(held(&p).is_empty());
        p.give(dirty(MIN));
        p.give(dirty(MAX));
        assert_eq!(held(&p), [MIN, MAX]);
    }

    #[test]
    fn total_is_bounded_and_the_oldest_go_first() {
        let p = Pool::new();
        let fit = MAX_TOTAL_BYTES / MAX_BYTES;
        p.give(dirty(MIN));
        for _ in 0..fit - 1 {
            p.give(dirty(MAX));
        }
        assert_eq!(held(&p).len(), fit);
        p.give(dirty(MAX));
        assert_eq!(held(&p), vec![MAX; fit]);
        p.give(dirty(2 * MIN));
        assert_eq!(held(&p).len(), fit);
        assert_eq!(held(&p)[fit - 1], 2 * MIN);
    }
}
