use std::alloc::{GlobalAlloc, Layout, System};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::ptr::NonNull;
use std::slice::{from_raw_parts, from_raw_parts_mut};

pub const ALIGN_AVX2: usize = 32;
pub const ALIGN_AVX512: usize = 64;
pub const ALIGN_CACHELINE: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct AlignedAlloc<const ALIGN: usize>;

unsafe impl<const ALIGN: usize> GlobalAlloc for AlignedAlloc<ALIGN> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let align = ALIGN.max(layout.align());
        let size = layout.size();
        let adjusted = Layout::from_size_align_unchecked(size, align);
        System.alloc(adjusted)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let align = ALIGN.max(layout.align());
        let adjusted = Layout::from_size_align_unchecked(layout.size(), align);
        System.dealloc(ptr, adjusted)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let align = ALIGN.max(layout.align());
        let adjusted = Layout::from_size_align_unchecked(layout.size(), align);
        let new_adjusted = Layout::from_size_align_unchecked(new_size, align);
        System.realloc(ptr, adjusted, new_adjusted.size())
    }
}

pub struct AlignedVec<T, const ALIGN: usize = ALIGN_AVX512> {
    ptr: NonNull<T>,
    alloc_ptr: *mut u8,
    cap: usize,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T, const ALIGN: usize> AlignedVec<T, ALIGN> {
    const CHECK: () = assert!(ALIGN >= std::mem::align_of::<T>(), "ALIGN must be >= T's natural alignment");
    const CHECK_POW2: () = assert!(ALIGN.is_power_of_two(), "ALIGN must be a power of two");

    pub fn new() -> Self {
        let _ = Self::CHECK;
        let _ = Self::CHECK_POW2;
        AlignedVec {
            ptr: NonNull::dangling(),
            alloc_ptr: std::ptr::null_mut(),
            cap: 0,
            len: 0,
            _marker: PhantomData,
        }
    }

    fn do_alloc(count: usize) -> (*mut T, *mut u8, usize) {
        if count == 0 {
            return (NonNull::dangling().as_ptr(), std::ptr::null_mut(), 0);
        }
        let align = ALIGN.max(std::mem::align_of::<T>());
        let elem_size = std::mem::size_of::<T>();
        let raw_size = elem_size.checked_mul(count).expect("capacity overflow");
        let padded_size = raw_size.next_multiple_of(align);
        let over_alloc = padded_size + align;

        let layout = Layout::from_size_align(over_alloc, 1).expect("invalid layout");
        let raw_ptr = unsafe { std::alloc::alloc(layout) };
        if raw_ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let raw_addr = raw_ptr as usize;
        let aligned_addr = raw_addr.next_multiple_of(align);
        let aligned_ptr = aligned_addr as *mut T;
        assert!(aligned_addr % align == 0);
        (aligned_ptr, raw_ptr, count)
    }

    unsafe fn do_dealloc(alloc_ptr: *mut u8, count: usize) {
        if alloc_ptr.is_null() {
            return;
        }
        let align = ALIGN.max(std::mem::align_of::<T>());
        let elem_size = std::mem::size_of::<T>();
        let raw_size = elem_size.saturating_mul(count);
        let padded_size = raw_size.next_multiple_of(align);
        let over_alloc = padded_size + align;
        let layout = Layout::from_size_align(over_alloc, 1).unwrap();
        std::alloc::dealloc(alloc_ptr, layout);
    }

    pub fn with_capacity(cap: usize) -> Self {
        let _ = Self::CHECK;
        let _ = Self::CHECK_POW2;
        if cap == 0 {
            return Self::new();
        }
        let (ptr, alloc_ptr, real_cap) = Self::do_alloc(cap);
        AlignedVec {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            alloc_ptr,
            cap: real_cap,
            len: 0,
            _marker: PhantomData,
        }
    }

    pub fn zeros(len: usize) -> Self
    where
        T: Clone + Default,
    {
        let mut v = Self::with_capacity(len);
        v.len = len;
        let slice: &mut [T] = unsafe { from_raw_parts_mut(v.ptr.as_ptr(), len) };
        for s in slice.iter_mut() {
            unsafe {
                std::ptr::write(s, T::default());
            }
        }
        v
    }

    pub fn from_vec(v: Vec<T>) -> Self {
        let mut aligned = Self::with_capacity(v.len());
        for item in v {
            aligned.push(item);
        }
        aligned
    }

    pub fn from_slice(s: &[T]) -> Self
    where
        T: Clone,
    {
        let mut aligned = Self::with_capacity(s.len());
        for item in s {
            aligned.push(item.clone());
        }
        aligned
    }

    pub fn push(&mut self, value: T) {
        if self.len == self.cap {
            self.grow();
        }
        unsafe {
            std::ptr::write(self.ptr.as_ptr().add(self.len), value);
        }
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            unsafe { Some(std::ptr::read(self.ptr.as_ptr().add(self.len))) }
        }
    }

    pub fn clear(&mut self) {
        while self.pop().is_some() {}
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn into_vec(self) -> Vec<T> {
        let mut v = Vec::with_capacity(self.len);
        for i in 0..self.len {
            unsafe {
                v.push(std::ptr::read(self.ptr.as_ptr().add(i)));
            }
        }
        std::mem::forget(self);
        v
    }

    pub fn alignment_check(&self) -> bool {
        let addr = self.ptr.as_ptr() as usize;
        addr % ALIGN == 0
    }

    fn grow(&mut self) {
        let new_cap = if self.cap == 0 {
            4
        } else {
            self.cap * 2
        };
        let (new_ptr, new_alloc_ptr, real_cap) = Self::do_alloc(new_cap);
        if self.cap > 0 && self.len > 0 {
            let copy_bytes = std::mem::size_of::<T>() * self.len;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr.as_ptr() as *const u8,
                    new_ptr as *mut u8,
                    copy_bytes,
                );
            }
            unsafe {
                Self::do_dealloc(self.alloc_ptr, self.cap);
            }
        } else if !self.alloc_ptr.is_null() {
            unsafe {
                Self::do_dealloc(self.alloc_ptr, self.cap);
            }
        }

        self.ptr = unsafe { NonNull::new_unchecked(new_ptr) };
        self.alloc_ptr = new_alloc_ptr;
        self.cap = real_cap;
    }

    pub fn resize(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        while self.len < new_len {
            self.push(value.clone());
        }
        while self.len > new_len {
            self.pop();
        }
    }

    pub fn extend_from_slice(&mut self, s: &[T])
    where
        T: Clone,
    {
        for item in s {
            self.push(item.clone());
        }
    }
}

impl<T, const ALIGN: usize> Default for AlignedVec<T, ALIGN> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const ALIGN: usize> Drop for AlignedVec<T, ALIGN> {
    fn drop(&mut self) {
        if self.cap > 0 {
            for i in 0..self.len {
                unsafe {
                    std::ptr::drop_in_place(self.ptr.as_ptr().add(i));
                }
            }
            unsafe {
                Self::do_dealloc(self.alloc_ptr, self.cap);
            }
        }
    }
}

impl<T, const ALIGN: usize> Clone for AlignedVec<T, ALIGN>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        let mut new = Self::with_capacity(self.len);
        for i in 0..self.len {
            unsafe {
                new.push((*self.ptr.as_ptr().add(i)).clone());
            }
        }
        new
    }
}

impl<T, const ALIGN: usize> Deref for AlignedVec<T, ALIGN> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> DerefMut for AlignedVec<T, ALIGN> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T, const ALIGN: usize> AsRef<[T]> for AlignedVec<T, ALIGN> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> AsMut<[T]> for AlignedVec<T, ALIGN> {
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const ALIGN: usize> Index<usize> for AlignedVec<T, ALIGN> {
    type Output = T;

    fn index(&self, idx: usize) -> &Self::Output {
        assert!(idx < self.len);
        unsafe { &*self.ptr.as_ptr().add(idx) }
    }
}

impl<T, const ALIGN: usize> IndexMut<usize> for AlignedVec<T, ALIGN> {
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        assert!(idx < self.len);
        unsafe { &mut *self.ptr.as_ptr().add(idx) }
    }
}

impl<T, const ALIGN: usize> IntoIterator for AlignedVec<T, ALIGN> {
    type Item = T;
    type IntoIter = AlignedVecIter<T, ALIGN>;

    fn into_iter(self) -> Self::IntoIter {
        let ptr = self.ptr;
        let alloc_ptr = self.alloc_ptr;
        let len = self.len;
        let cap = self.cap;
        std::mem::forget(self);
        AlignedVecIter {
            ptr,
            alloc_ptr,
            idx: 0,
            end: len,
            cap,
            _marker: PhantomData,
        }
    }
}

pub struct AlignedVecIter<T, const ALIGN: usize> {
    ptr: NonNull<T>,
    alloc_ptr: *mut u8,
    idx: usize,
    end: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

impl<T, const ALIGN: usize> Iterator for AlignedVecIter<T, ALIGN> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.idx == self.end {
            None
        } else {
            let val = unsafe { std::ptr::read(self.ptr.as_ptr().add(self.idx)) };
            self.idx += 1;
            Some(val)
        }
    }
}

impl<T, const ALIGN: usize> Drop for AlignedVecIter<T, ALIGN> {
    fn drop(&mut self) {
        if self.cap > 0 {
            for i in self.idx..self.end {
                unsafe {
                    std::ptr::drop_in_place(self.ptr.as_ptr().add(i));
                }
            }
            unsafe {
                AlignedVec::<T, ALIGN>::do_dealloc(self.alloc_ptr, self.cap);
            }
        }
    }
}

impl<T, const ALIGN: usize> From<Vec<T>> for AlignedVec<T, ALIGN> {
    fn from(v: Vec<T>) -> Self {
        Self::from_vec(v)
    }
}

impl<T, const ALIGN: usize> From<&[T]> for AlignedVec<T, ALIGN>
where
    T: Clone,
{
    fn from(s: &[T]) -> Self {
        Self::from_slice(s)
    }
}

unsafe impl<T: Send, const ALIGN: usize> Send for AlignedVec<T, ALIGN> {}
unsafe impl<T: Sync, const ALIGN: usize> Sync for AlignedVec<T, ALIGN> {}

impl<T: std::fmt::Debug, const ALIGN: usize> std::fmt::Debug for AlignedVec<T, ALIGN> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let addr = self.ptr.as_ptr() as usize;
        f.debug_struct("AlignedVec")
            .field("align", &ALIGN)
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("addr", &format_args!("{:#018x}", addr))
            .field("aligned_ok", &(addr % ALIGN == 0))
            .field("data", &self.as_slice())
            .finish()
    }
}

pub type IqBuffer<const ALIGN: usize = ALIGN_AVX512> = AlignedVec<num_complex::Complex64, ALIGN>;
pub type F32Buffer<const ALIGN: usize = ALIGN_AVX512> = AlignedVec<f32, ALIGN>;
pub type F64Buffer<const ALIGN: usize = ALIGN_AVX512> = AlignedVec<f64, ALIGN>;

pub fn assert_aligned<T>(ptr: *const T, align: usize) {
    let addr = ptr as usize;
    assert!(
        addr % align == 0,
        "memory alignment violation: pointer {:#018x} not aligned to {} bytes (mod = {})",
        addr,
        align,
        addr % align
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn test_avx512_alignment() {
        let v: AlignedVec<i32, ALIGN_AVX512> = AlignedVec::from_vec(vec![1, 2, 3, 4, 5]);
        assert!(v.alignment_check());
        assert_eq!(v.as_ptr() as usize % ALIGN_AVX512, 0);
    }

    #[test]
    fn test_avx2_alignment() {
        let v: AlignedVec<Complex64, ALIGN_AVX2> = AlignedVec::from_slice(
            &[Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)]
        );
        assert!(v.alignment_check());
        assert_eq!(v.as_ptr() as usize % ALIGN_AVX2, 0);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0], Complex64::new(1.0, 2.0));
    }

    #[test]
    fn test_grow_and_clone() {
        let mut v: AlignedVec<f64, ALIGN_AVX512> = AlignedVec::new();
        for i in 0..1000 {
            v.push(i as f64);
        }
        assert!(v.alignment_check());
        assert_eq!(v.len(), 1000);

        let v2 = v.clone();
        assert!(v2.alignment_check());
        assert_eq!(v2[999], 999.0);
    }

    #[test]
    fn test_zeros() {
        let v: AlignedVec<Complex64, ALIGN_AVX512> = AlignedVec::zeros(4096);
        assert!(v.alignment_check());
        assert_eq!(v.len(), 4096);
        assert_eq!(v[0], Complex64::new(0.0, 0.0));
        assert_eq!(v[4095], Complex64::new(0.0, 0.0));
    }

    #[test]
    fn test_into_iter() {
        let v: AlignedVec<i32, ALIGN_AVX512> = AlignedVec::from_vec(vec![10, 20, 30]);
        let collected: Vec<i32> = v.into_iter().collect();
        assert_eq!(collected, vec![10, 20, 30]);
    }

    #[test]
    fn test_deref_as_slice() {
        let v: AlignedVec<f32, ALIGN_AVX512> = AlignedVec::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let slice: &[f32] = &v;
        assert_eq!(slice, &[1.0, 2.0, 3.0, 4.0]);
        let addr = slice.as_ptr() as usize;
        assert_eq!(addr % ALIGN_AVX512, 0);
    }
}
