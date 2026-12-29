//! Darwin's large malloc cache can keep hundreds of MiB dirty between
//! a sequence of 2048 proofs and the next 8K export. Only the requesting
//! trial thread opts into anonymous pages. No change to image layout, the
//! allocator of small objects, other threads, exports or historical replay.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr::null_mut,
    sync::atomic::{AtomicPtr, Ordering},
};

thread_local! { static ENABLED: Cell<bool> = const { Cell::new(false) }; }

// The guard must restore the same thread-local flag it changed.
pub(super) struct Scope(bool, std::marker::PhantomData<*mut ()>);
impl Scope {
    pub(super) fn enter() -> Self {
        Self(ENABLED.replace(true), std::marker::PhantomData)
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ENABLED.set(self.0);
    }
}

unsafe extern "C" {
    fn gilt_trial_map(length: usize) -> *mut u8;
    fn gilt_trial_unmap(ptr: *mut u8, length: usize);
}

// Deallocation can happen on another thread or after Scope ends. A fixed
// registry avoids recursion into malloc and keeps overflow on System.
static PAGES: [AtomicPtr<u8>; 64] = [const { AtomicPtr::new(null_mut()) }; 64];
// Leave a 2048 × 512 RGB strip (12 MiB) and repeatedly used DIR planes to
// System. Full 2048 RGB frames still bypass its large-block cache.
const MIN: usize = 16 << 20;
#[inline]
fn large(layout: Layout) -> bool {
    layout.size() >= MIN && layout.align() <= 4096
}

#[inline(never)]
fn reserve(layout: Layout) -> Option<*mut u8> {
    if !ENABLED.try_with(Cell::get).unwrap_or(false) {
        return None;
    }
    // SAFETY: anonymous, read/write, page aligned, and zero-filled on Darwin.
    let ptr = unsafe { gilt_trial_map(layout.size()) };
    if ptr.is_null() {
        return None;
    }
    for slot in &PAGES {
        if slot
            .compare_exchange(null_mut(), ptr, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            return Some(ptr);
        }
    }
    // SAFETY: not published. The caller will allocate through System.
    unsafe { gilt_trial_unmap(ptr, layout.size()) };
    None
}

#[global_allocator]
static STORAGE: TrialStorage = TrialStorage;
struct TrialStorage;

// Called only after the size and alignment check. Membership must not
// depend on the current thread or on whether its trial has ended.
#[inline(never)]
fn registered(p: *mut u8) -> Option<&'static AtomicPtr<u8>> {
    PAGES.iter().find(|slot| slot.load(Ordering::Acquire) == p)
}

#[inline(never)]
unsafe fn release_large(p: *mut u8, l: Layout) {
    // Claim the slot before unmapping so the address is never reused
    // while a registry entry is still visible to another trial.
    if registered(p).is_some_and(|slot| {
        slot.compare_exchange(p, null_mut(), Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }) {
        unsafe { gilt_trial_unmap(p, l.size()) };
    } else {
        unsafe { System.dealloc(p, l) };
    }
}

#[inline(never)]
unsafe fn resize_large(p: *mut u8, l: Layout, n: usize) -> *mut u8 {
    if registered(p).is_none() {
        return unsafe { System.realloc(p, l, n) };
    }
    // SAFETY: GlobalAlloc::realloc guarantees a valid new size and
    // exclusive access to the old range until a replacement succeeds.
    unsafe {
        let q = STORAGE.alloc(Layout::from_size_align_unchecked(n, l.align()));
        if !q.is_null() {
            std::ptr::copy_nonoverlapping(p, q, n.min(l.size()));
            release_large(p, l);
        }
        q
    }
}

// SAFETY: only pointers returned by reserve have registry entries. Layout
// accompanies ownership through Vec moves, reallocations and cross-thread drops.
unsafe impl GlobalAlloc for TrialStorage {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if large(l) {
            if let Some(p) = reserve(l) {
                return p;
            }
        }
        unsafe { System.alloc(l) }
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if large(l) {
            if let Some(p) = reserve(l) {
                return p;
            }
        }
        unsafe { System.alloc_zeroed(l) }
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if large(l) {
            unsafe { release_large(p, l) }
        } else {
            unsafe { System.dealloc(p, l) }
        }
    }
    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if large(l) {
            unsafe { resize_large(p, l, n) }
        } else {
            unsafe { System.realloc(p, l, n) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    fn mapped(v: &[u8]) -> bool {
        PAGES
            .iter()
            .any(|s| std::ptr::eq(s.load(Ordering::Acquire), v.as_ptr()))
    }

    #[test]
    fn trial_only_page_lifetime_is_independent_of_worker_and_scope() {
        let _serial = SERIAL.lock().unwrap();
        let mut image = {
            let _trial = Scope::enter();
            let small = vec![0u8; MIN - 1];
            assert!(!mapped(&small));
            let mut v = vec![0u8; MIN];
            assert!(mapped(&v));
            assert_eq!((v[0], v[MIN - 1]), (0, 0));
            v[MIN - 1] = 91;
            v.push(87);
            assert!(mapped(&v));
            assert_eq!(v[MIN - 1], 91);
            v
        };
        assert!(!mapped(&vec![0u8; MIN]));
        assert!(mapped(&image));
        image.shrink_to_fit();
        assert_eq!(image[MIN], 87);
        assert!(!mapped(&image));
        let moved = {
            let _trial = Scope::enter();
            vec![21u8; MIN]
        };
        assert!(mapped(&moved));
        std::thread::spawn(move || {
            assert_eq!(moved[MIN - 1], 21);
            drop(moved);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn short_bands_stay_on_system_and_nested_scopes_restore_the_caller() {
        let _serial = SERIAL.lock().unwrap();
        let outer = Scope::enter();
        assert!(!mapped(&vec![0u8; 2048 * 512 * 12]));
        let before = Scope::enter();
        let rgb = vec![0u8; 2048 * 1536 * 12];
        assert!(mapped(&rgb));
        drop(before);
        assert!(mapped(&vec![0u8; MIN]));
        drop(outer);
        let addr = rgb.as_ptr().cast_mut();
        drop(rgb);
        assert!(registered(addr).is_none());
        assert!(!mapped(&vec![0u8; MIN]));
    }

    #[test]
    fn full_registry_falls_back_to_system_without_evicting_live_pages() {
        let _serial = SERIAL.lock().unwrap();
        let _trial = Scope::enter();
        let pages: Vec<_> = (0..=PAGES.len()).map(|_| vec![0u8; MIN]).collect();
        assert!(pages.iter().any(|v| !mapped(v)));
        assert!(pages.iter().any(|v| mapped(v)));
    }
}
