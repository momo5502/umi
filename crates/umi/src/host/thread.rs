//! The host thread running a vCPU, as other threads see it: enough to stop it while they patch code
//! it may be executing (ARCHITECTURE §8).

/// A host thread. `current()` names the calling thread; `suspend()` stops it until the returned guard
/// drops, with the stop complete (not merely requested) when it returns.
pub use os::{Suspended, Thread};

#[cfg(windows)]
mod os {
    use windows_sys::Win32::Foundation::{CloseHandle, DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, ResumeThread, SuspendThread};

    pub struct Thread(HANDLE);

    // SAFETY: a real thread handle, usable from any thread.
    unsafe impl Send for Thread {}
    unsafe impl Sync for Thread {}

    pub struct Suspended<'a>(&'a Thread);

    impl Thread {
        pub fn current() -> Option<Thread> {
            let mut h: HANDLE = core::ptr::null_mut();
            // SAFETY: duplicating the pseudo handle of the current thread into a real one.
            let ok = unsafe { DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mut h, 0, 0, DUPLICATE_SAME_ACCESS) };
            (ok != 0).then_some(Thread(h))
        }

        pub fn suspend(&self) -> Option<Suspended<'_>> {
            // SAFETY: a valid thread handle.
            if unsafe { SuspendThread(self.0) } == u32::MAX {
                return None;
            }
            // SuspendThread is asynchronous: GetThreadContext only returns once the thread has
            // actually stopped. It needs a 16-byte aligned CONTEXT (windows-sys only guarantees 8).
            #[repr(C, align(16))]
            struct Aligned(CONTEXT);
            // SAFETY: plain data.
            let mut ctx: Aligned = unsafe { core::mem::zeroed() };
            ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            // SAFETY: a valid handle and an aligned, writable CONTEXT.
            if unsafe { GetThreadContext(self.0, &mut ctx.0) } == 0 {
                unsafe { ResumeThread(self.0) };
                return None;
            }
            Some(Suspended(self))
        }
    }

    impl Drop for Suspended<'_> {
        fn drop(&mut self) {
            // SAFETY: the thread this guard suspended.
            unsafe { ResumeThread(self.0 .0) };
        }
    }

    impl Drop for Thread {
        fn drop(&mut self) {
            // SAFETY: owned by this struct.
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(target_os = "linux")]
mod os {
    //! Linux has no SuspendThread: a real-time signal makes the target park inside its handler,
    //! acknowledging once it is there, until it is released. The handler's return (sigreturn)
    //! serializes the thread's instruction stream against code patched meanwhile.
    use core::cell::Cell;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Once};
    use std::time::{Duration, Instant};

    const RUNNING: u32 = 0;
    const REQUESTED: u32 = 1;
    const PARKED: u32 = 2;
    const RELEASED: u32 = 3;

    /// How long a suspender waits for the target to park before giving up (the target then just
    /// drops stale translations at its next dispatcher entry).
    const PARK_TIMEOUT: Duration = Duration::from_secs(1);

    struct Park {
        state: AtomicU32,
    }

    thread_local! {
        static CURRENT: Cell<*const Park> = const { Cell::new(core::ptr::null()) };
    }

    pub struct Thread {
        handle: libc::pthread_t,
        park: Arc<Park>,
        /// The registering thread's signal mask before the park signal was unblocked.
        previous_mask: libc::sigset_t,
    }

    // SAFETY: a pthread_t names the thread from anywhere; the park state is atomic.
    unsafe impl Send for Thread {}
    unsafe impl Sync for Thread {}

    pub struct Suspended<'a>(&'a Thread);

    fn park_signal() -> libc::c_int {
        libc::SIGRTMIN() + 7
    }

    static mut PREVIOUS: core::mem::MaybeUninit<libc::sigaction> = core::mem::MaybeUninit::uninit();

    /// The signal wasn't a park request: hand it to whoever had it before.
    unsafe fn chain(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        // SAFETY: written once by `install` before the handler can run.
        let previous = unsafe { (*core::ptr::addr_of!(PREVIOUS)).assume_init_ref() };
        let h = previous.sa_sigaction;
        if h == libc::SIG_IGN || h == libc::SIG_DFL {
            return;
        }
        if previous.sa_flags & libc::SA_SIGINFO != 0 {
            let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) = unsafe { core::mem::transmute(h) };
            f(sig, info, uc);
        } else {
            let f: extern "C" fn(libc::c_int) = unsafe { core::mem::transmute(h) };
            f(sig);
        }
    }

    extern "C" fn on_park(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        let park = CURRENT.with(|c| c.get());
        // SAFETY: the Park outlives the registration that published it.
        if park.is_null()
            || unsafe { &*park }.state.compare_exchange(REQUESTED, PARKED, Ordering::AcqRel, Ordering::Acquire).is_err()
        {
            unsafe { chain(sig, info, uc) };
            return;
        }
        let park = unsafe { &*park };
        while park.state.load(Ordering::Acquire) != RELEASED {
            core::hint::spin_loop();
        }
        park.state.store(RUNNING, Ordering::Release);
    }

    fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: installs a process-wide handler for a signal reserved for this.
            unsafe {
                let mut action: libc::sigaction = core::mem::zeroed();
                action.sa_sigaction = on_park as *const () as usize;
                action.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART | libc::SA_ONSTACK;
                libc::sigemptyset(&mut action.sa_mask);
                let previous = (*core::ptr::addr_of_mut!(PREVIOUS)).as_mut_ptr();
                assert_eq!(libc::sigaction(park_signal(), &action, previous), 0, "sigaction failed");
            }
        });
    }

    impl Thread {
        pub fn current() -> Option<Thread> {
            install();
            // A thread created with the signal blocked could never be parked; the mask is restored
            // when the registration ends.
            // SAFETY: changes only this thread's mask.
            let previous_mask = unsafe {
                let mut set: libc::sigset_t = core::mem::zeroed();
                let mut previous: libc::sigset_t = core::mem::zeroed();
                libc::sigemptyset(&mut set);
                libc::sigaddset(&mut set, park_signal());
                libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, &mut previous);
                previous
            };
            let park = Arc::new(Park { state: AtomicU32::new(RUNNING) });
            CURRENT.with(|c| c.set(Arc::as_ptr(&park)));
            // SAFETY: always valid for the calling thread.
            Some(Thread { handle: unsafe { libc::pthread_self() }, park, previous_mask })
        }

        pub fn suspend(&self) -> Option<Suspended<'_>> {
            if self.park.state.compare_exchange(RUNNING, REQUESTED, Ordering::AcqRel, Ordering::Acquire).is_err() {
                return None;
            }
            // SAFETY: the thread is alive while it is registered (its registration outlives this).
            if unsafe { libc::pthread_kill(self.handle, park_signal()) } != 0 {
                self.park.state.store(RUNNING, Ordering::Release);
                return None;
            }
            let deadline = Instant::now() + PARK_TIMEOUT;
            while self.park.state.load(Ordering::Acquire) != PARKED {
                if Instant::now() > deadline
                    && self.park.state.compare_exchange(REQUESTED, RUNNING, Ordering::AcqRel, Ordering::Acquire).is_ok()
                {
                    return None;
                }
                std::thread::yield_now();
            }
            Some(Suspended(self))
        }
    }

    impl Drop for Suspended<'_> {
        fn drop(&mut self) {
            self.0.park.state.store(RELEASED, Ordering::Release);
            while self.0.park.state.load(Ordering::Acquire) == RELEASED {
                std::thread::yield_now();
            }
        }
    }

    impl Drop for Thread {
        /// Runs on the registered thread, when its `run` ends.
        fn drop(&mut self) {
            CURRENT.with(|c| {
                if c.get() == Arc::as_ptr(&self.park) {
                    c.set(core::ptr::null());
                }
            });
            // SAFETY: restores this thread's own mask.
            unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.previous_mask, core::ptr::null_mut()) };
        }
    }
}
