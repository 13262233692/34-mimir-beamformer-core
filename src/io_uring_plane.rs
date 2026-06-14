use thiserror::Error;

#[derive(Error, Debug)]
pub enum IoPlaneError {
    #[error("io_uring setup failed: {0}")]
    UringSetup(String),
    #[error("file open failed: {0}")]
    FileOpen(String),
    #[error("O_DIRECT alignment violated: buffer {ptr:#x} not aligned to {align}")]
    Alignment { ptr: usize, align: usize },
    #[error("I/O completion error: {0}")]
    Completion(String),
    #[error("buffer pool exhausted")]
    BufferPoolExhausted,
    #[error("platform not supported: io_uring requires Linux")]
    PlatformUnsupported,
}

pub struct DirectIoBuffer {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

impl DirectIoBuffer {
    pub fn allocate(size: usize, align: usize) -> Result<Self, IoPlaneError> {
        let layout = std::alloc::Layout::from_size_align(size, align)
            .map_err(|e| IoPlaneError::UringSetup(e.to_string()))?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(IoPlaneError::UringSetup("allocation failed".into()));
        }
        if (ptr as usize) % align != 0 {
            return Err(IoPlaneError::Alignment {
                ptr: ptr as usize,
                align,
            });
        }
        Ok(DirectIoBuffer { ptr, len: size, align })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for DirectIoBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let layout = std::alloc::Layout::from_size_align(self.len, self.align).unwrap();
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

unsafe impl Send for DirectIoBuffer {}
unsafe impl Sync for DirectIoBuffer {}

struct BufferSlot {
    buffer: DirectIoBuffer,
    in_use: bool,
}

pub struct BufferPool {
    slots: Vec<BufferSlot>,
    align: usize,
    slot_size: usize,
}

impl BufferPool {
    pub fn new(slot_size: usize, n_slots: usize, align: usize) -> Result<Self, IoPlaneError> {
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let buf = DirectIoBuffer::allocate(slot_size, align)?;
            slots.push(BufferSlot {
                buffer: buf,
                in_use: false,
            });
        }
        Ok(BufferPool {
            slots,
            align,
            slot_size,
        })
    }

    pub fn acquire(&mut self) -> Option<&mut DirectIoBuffer> {
        for slot in &mut self.slots {
            if !slot.in_use {
                slot.in_use = true;
                return Some(&mut slot.buffer);
            }
        }
        None
    }

    pub fn release(&mut self, ptr: *const u8) {
        for slot in &mut self.slots {
            if slot.buffer.ptr == ptr as *mut u8 {
                slot.in_use = false;
                return;
            }
        }
    }

    pub fn slot_size(&self) -> usize {
        self.slot_size
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;

    use io_uring::opcode::Read;
    use io_uring::types::Fd;
    use io_uring::IoUring;
    use log::info;
    use nix::sys::stat::fstat;

    use super::*;

    const SECTOR_SIZE: usize = 512;
    const O_DIRECT: i32 = 0x4000;

    pub struct UringIoPlane {
        ring: IoUring,
        fd: Fd,
        file_size: u64,
        block_size: usize,
        depth: u32,
        pool: BufferPool,
    }

    impl UringIoPlane {
        pub fn new(path: &str, depth: u32, block_size: usize) -> Result<Self, IoPlaneError> {
            let ring = IoUring::new(depth)
                .map_err(|e| IoPlaneError::UringSetup(e.to_string()))?;

            let file = OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
                .map_err(|e| IoPlaneError::FileOpen(e.to_string()))?;

            let raw_fd = file.as_raw_fd();
            let fd = Fd(raw_fd);
            let stat = fstat(raw_fd).map_err(|e| IoPlaneError::FileOpen(e.to_string()))?;
            let file_size = stat.st_size as u64;

            info!(
                "UringIoPlane: opened {} (fd={}, size={} bytes, block_size={}, depth={})",
                path, raw_fd, file_size, block_size, depth
            );

            let n_buffers = (depth * 2) as usize;
            let pool = BufferPool::new(block_size, n_buffers, SECTOR_SIZE)?;

            std::mem::forget(file);

            Ok(UringIoPlane {
                ring,
                fd,
                file_size,
                block_size,
                depth,
                pool,
            })
        }

        pub fn file_size(&self) -> u64 {
            self.file_size
        }

        pub fn read_sequential_batch(
            &mut self,
            offset: u64,
            n_blocks: usize,
        ) -> Result<Vec<(u64, Vec<u8>)>, IoPlaneError> {
            let submission = self.ring.submission();
            let mut issued = 0usize;

            for i in 0..n_blocks {
                let cur_offset = offset + (i as u64) * (self.block_size as u64);
                if cur_offset >= self.file_size {
                    break;
                }

                let buf = self.pool.acquire().ok_or(IoPlaneError::BufferPoolExhausted)?;
                let read_e = Read::new(
                    self.fd,
                    buf.as_mut_slice().as_mut_ptr(),
                    self.block_size as u32,
                )
                .offset(cur_offset as i64)
                .build()
                .user_data(i as u64);

                unsafe {
                    submission
                        .push(&read_e)
                        .map_err(|e| IoPlaneError::UringSetup(format!("submit failed: {}", e)))?;
                }
                issued += 1;
            }

            drop(submission);

            self.ring
                .submit()
                .map_err(|e| IoPlaneError::UringSetup(e.to_string()))?;

            let mut results = Vec::with_capacity(issued);
            for _ in 0..issued {
                let cqe = self
                    .ring
                    .completion()
                    .next()
                    .ok_or(IoPlaneError::Completion("no completion".into()))?;
                let idx = cqe.user_data() as usize;
                let res = cqe.result();
                if res < 0 {
                    return Err(IoPlaneError::Completion(format!(
                        "read error at block {}: {}",
                        idx, res
                    )));
                }
                let read_bytes = res as usize;
                let block_offset = offset + (idx as u64) * (self.block_size as u64);
                let data = vec![0u8; read_bytes];
                results.push((block_offset, data));
            }

            Ok(results)
        }

        pub fn streaming_read_loop<F>(
            &mut self,
            start_offset: u64,
            mut handler: F,
        ) -> Result<(), IoPlaneError>
        where
            F: FnMut(u64, &[u8]),
        {
            let mut current_offset = start_offset;
            let n_blocks = self.depth as usize;

            loop {
                let results = self.read_sequential_batch(current_offset, n_blocks)?;
                if results.is_empty() {
                    break;
                }
                for (off, data) in &results {
                    handler(*off, data);
                }
                let last_off = results.last().unwrap().0;
                let last_len = results.last().unwrap().1.len() as u64;
                current_offset = last_off + last_len;
                if current_offset >= self.file_size {
                    break;
                }
            }

            Ok(())
        }
    }

    pub struct UringStreamConfig {
        pub device_path: String,
        pub depth: u32,
        pub block_size: usize,
        pub ring_count: usize,
    }

    pub struct UringStreamPool {
        planes: Vec<UringIoPlane>,
        config: UringStreamConfig,
    }

    impl UringStreamPool {
        pub fn new(config: UringStreamConfig) -> Result<Self, IoPlaneError> {
            let mut planes = Vec::with_capacity(config.ring_count);
            for i in 0..config.ring_count {
                let plane = UringIoPlane::new(&config.device_path, config.depth, config.block_size)?;
                info!("UringStreamPool: plane {} initialized", i);
                planes.push(plane);
            }
            Ok(UringStreamPool { planes, config })
        }

        pub fn parallel_stream<F>(&mut self, handler: F) -> Result<(), IoPlaneError>
        where
            F: Fn(u64, &[u8]) + Clone,
        {
            let file_size = self.planes[0].file_size();
            let n_planes = self.planes.len() as u64;
            let chunk_size = (file_size / n_planes).next_multiple_of(self.config.block_size as u64);

            for (i, plane) in self.planes.iter_mut().enumerate() {
                let start_offset = (i as u64) * chunk_size;
                let h = handler.clone();
                plane.streaming_read_loop(start_offset, move |off, data| {
                    h(off, data);
                })?;
            }

            Ok(())
        }

        pub fn plane(&mut self, idx: usize) -> &mut UringIoPlane {
            &mut self.planes[idx]
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{UringIoPlane, UringStreamConfig, UringStreamPool};

#[cfg(not(target_os = "linux"))]
mod stub_impl {
    use super::*;

    pub struct UringStreamConfig {
        pub device_path: String,
        pub depth: u32,
        pub block_size: usize,
        pub ring_count: usize,
    }

    pub struct UringStreamPool;

    impl UringStreamPool {
        pub fn new(_config: UringStreamConfig) -> Result<Self, IoPlaneError> {
            Err(IoPlaneError::PlatformUnsupported)
        }

        pub fn parallel_stream<F>(&mut self, _handler: F) -> Result<(), IoPlaneError>
        where
            F: Fn(u64, &[u8]) + Clone,
        {
            Err(IoPlaneError::PlatformUnsupported)
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use stub_impl::{UringStreamConfig, UringStreamPool};
