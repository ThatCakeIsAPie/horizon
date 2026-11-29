//! Process-wide counts of the Earth stores alive and of the decoded tiles they keep in memory: for
//! `horizon-ctl status`, and to check that a left world dropped its stores (every count back to 0).
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// One kind of store: how many are alive and the decoded tiles they keep together.
pub struct Gauge {
    pub name: &'static str,
    /// About how much one decoded tile takes, for [`Gauge::bytes`].
    pub tile_bytes: usize,
    stores: AtomicUsize,
    tiles: AtomicUsize,
}

impl Gauge {
    pub const fn new(name: &'static str, tile_bytes: usize) -> Self {
        Self {
            name,
            tile_bytes,
            stores: AtomicUsize::new(0),
            tiles: AtomicUsize::new(0),
        }
    }
    /// Stores of this kind alive.
    pub fn stores(&self) -> usize {
        self.stores.load(Relaxed)
    }
    /// Decoded tiles they keep in memory.
    pub fn tiles(&self) -> usize {
        self.tiles.load(Relaxed)
    }
    /// About the bytes those tiles take.
    pub fn bytes(&self) -> usize {
        self.tiles() * self.tile_bytes
    }
}

/// Elevation tiles ([`crate::TileStore`]): 256 x 256 heights and their extras, about 260 KiB.
pub static ELEVATION: Gauge = Gauge::new("elevation", 260 << 10);
/// Land cover tiles ([`crate::LandCoverStore`]): about 1 MiB at WorldCover's tiling.
pub static LAND_COVER: Gauge = Gauge::new("land_cover", 1 << 20);
/// Climate tiles ([`crate::ClimateStore`]): 512 KiB at CHELSA's tiling.
pub static CLIMATE: Gauge = Gauge::new("climate", 512 << 10);

/// Every kind of store.
pub fn gauges() -> [&'static Gauge; 3] {
    [&ELEVATION, &LAND_COVER, &CLIMATE]
}

/// A store's part of its gauge: one store while it lives, and the tiles it keeps.
pub(crate) struct Counted {
    gauge: &'static Gauge,
    tiles: AtomicUsize,
}

impl Counted {
    pub(crate) fn new(gauge: &'static Gauge) -> Self {
        gauge.stores.fetch_add(1, Relaxed);
        Self {
            gauge,
            tiles: AtomicUsize::new(0),
        }
    }
    /// The decoded tiles this store keeps.
    #[cfg(test)]
    pub(crate) fn tiles(&self) -> usize {
        self.tiles.load(Relaxed)
    }
    /// The store keeps `n` decoded tiles now.
    pub(crate) fn set_tiles(&self, n: usize) {
        let old = self.tiles.swap(n, Relaxed);
        if n >= old {
            self.gauge.tiles.fetch_add(n - old, Relaxed);
        } else {
            self.gauge.tiles.fetch_sub(old - n, Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.gauge.stores.fetch_sub(1, Relaxed);
        self.gauge.tiles.fetch_sub(*self.tiles.get_mut(), Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_store_takes_its_tiles_off() {
        static G: Gauge = Gauge::new("test", 10);
        let a = Counted::new(&G);
        let b = Counted::new(&G);
        a.set_tiles(3);
        b.set_tiles(2);
        a.set_tiles(1);
        assert_eq!((G.stores(), G.tiles(), G.bytes()), (2, 3, 30));
        drop(a);
        assert_eq!((G.stores(), G.tiles()), (1, 2));
        drop(b);
        assert_eq!((G.stores(), G.tiles()), (0, 0));
    }
}
