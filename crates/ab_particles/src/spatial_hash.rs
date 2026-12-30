//! 3D Uniform Spatial Hash Grid for O(n) neighbor queries (particle collisions & SPH fluids).

use ab_math::Vec3;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SpatialHashGrid {
    cell_size: f32,
    inv_cell_size: f32,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialHashGrid {
    pub fn new(cell_size: f32) -> Self {
        let cell_size = cell_size.max(1e-3);
        Self {
            cell_size,
            inv_cell_size: 1.0 / cell_size,
            cells: HashMap::new(),
        }
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    pub fn set_cell_size(&mut self, cell_size: f32) {
        let cell_size = cell_size.max(1e-3);
        if (self.cell_size - cell_size).abs() > 1e-5 {
            self.cell_size = cell_size;
            self.inv_cell_size = 1.0 / cell_size;
            self.cells.clear();
        }
    }

    /// Clears all particle entries while keeping bucket allocations to avoid per-frame churn.
    pub fn clear(&mut self) {
        for bucket in self.cells.values_mut() {
            bucket.clear();
        }
    }

    #[inline]
    pub fn cell_coords(&self, pos: Vec3) -> (i32, i32, i32) {
        (
            (pos.x * self.inv_cell_size).floor() as i32,
            (pos.y * self.inv_cell_size).floor() as i32,
            (pos.z * self.inv_cell_size).floor() as i32,
        )
    }

    #[inline]
    pub fn insert(&mut self, index: usize, pos: Vec3) {
        let key = self.cell_coords(pos);
        self.cells.entry(key).or_default().push(index);
    }

    /// Visits every particle index stored in the 3x3x3 cell neighborhood around `pos`.
    #[inline]
    pub fn for_each_neighbor(&self, pos: Vec3, mut f: impl FnMut(usize)) {
        let (cx, cy, cz) = self.cell_coords(pos);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in bucket {
                            f(idx);
                        }
                    }
                }
            }
        }
    }

    /// Appends candidate neighbor indices in the 3x3x3 neighborhood around `pos` into `out`.
    pub fn query_into(&self, pos: Vec3, out: &mut Vec<usize>) {
        out.clear();
        self.for_each_neighbor(pos, |idx| out.push(idx));
    }
}
