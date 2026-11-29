//! A left world's Earth stores leave nothing counted: the stores alive come back to 0 once they
//! are dropped (`horizon_earth::live`, `horizon-ctl status`'s memory). Its own test binary: the
//! counts are the process's, and no other test makes stores here at the same time. (The tiles a
//! store keeps are counted in its own unit tests.)
use horizon_earth::live::{CLIMATE, ELEVATION, LAND_COVER};
use horizon_earth::{ClimateStore, LandCoverStore};

#[test]
fn dropped_stores_take_their_counts_with_them() {
    let dir = std::env::temp_dir().join(format!("horizon-live-stores-{}", std::process::id()));
    for _ in 0..2 {
        let land = LandCoverStore::new(dir.join("l"), 8);
        let climate = ClimateStore::new(dir.join("c"), 8);
        let more_land = LandCoverStore::new(dir.join("l2"), 8);
        assert_eq!((LAND_COVER.stores(), CLIMATE.stores()), (2, 1));
        drop((land, climate, more_land));
        for gauge in horizon_earth::live::gauges() {
            assert_eq!((gauge.stores(), gauge.tiles()), (0, 0), "{}", gauge.name);
        }
    }
    assert_eq!(ELEVATION.stores(), 0);
    let _ = std::fs::remove_dir_all(dir);
}
