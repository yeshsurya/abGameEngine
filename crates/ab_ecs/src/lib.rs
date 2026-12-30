//! Lightweight Entity & Scene Graph with hierarchical 3D transform propagation.

use ab_math::{Mat4, Transform};

/// Generational handle identifying a live entity in a [`Scene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

/// Identifier referencing a mesh registered in the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshId(pub usize);

impl MeshId {
    pub const CUBE: Self = Self(0);
    pub const PLANE: Self = Self(1);
    pub const SPHERE: Self = Self(2);
}

/// Simple PBR-ready material properties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    pub color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            color: [0.85, 0.85, 0.9, 1.0],
            roughness: 0.45,
            metallic: 0.1,
        }
    }
}

impl Material {
    pub fn from_rgb(r: f32, g: f32, b: f32) -> Self {
        Self {
            color: [r, g, b, 1.0],
            ..Default::default()
        }
    }
}

/// Data attached to a scene entity.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub transform: Transform,
    pub parent: Option<Entity>,
    pub mesh: Option<MeshId>,
    pub material: Material,
    pub visible: bool,
}

/// Flattened draw item produced by [`Scene::collect_draw_items`].
#[derive(Debug, Clone, Copy)]
pub struct DrawItem {
    pub entity: Entity,
    pub mesh: MeshId,
    pub world_matrix: Mat4,
    pub material: Material,
}

struct Slot {
    generation: u32,
    node: Option<Node>,
}

/// Hierarchical 3D scene holding entities and their transforms/meshes.
#[derive(Default)]
pub struct Scene {
    slots: Vec<Slot>,
    free_list: Vec<u32>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spawn(&mut self, name: impl Into<String>, transform: Transform) -> Entity {
        let node = Node {
            name: name.into(),
            transform,
            parent: None,
            mesh: None,
            material: Material::default(),
            visible: true,
        };

        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index as usize];
            slot.node = Some(node);
            Entity {
                index,
                generation: slot.generation,
            }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(Slot {
                generation: 1,
                node: Some(node),
            });
            Entity {
                index,
                generation: 1,
            }
        }
    }

    pub fn spawn_mesh(
        &mut self,
        name: impl Into<String>,
        transform: Transform,
        mesh: MeshId,
        material: Material,
    ) -> Entity {
        let entity = self.spawn(name, transform);
        if let Some(node) = self.get_mut(entity) {
            node.mesh = Some(mesh);
            node.material = material;
        }
        entity
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        if let Some(slot) = self.slots.get_mut(entity.index as usize) {
            if slot.generation == entity.generation && slot.node.is_some() {
                slot.node = None;
                slot.generation = slot.generation.wrapping_add(1).max(1);
                self.free_list.push(entity.index);
                return true;
            }
        }
        false
    }

    pub fn get(&self, entity: Entity) -> Option<&Node> {
        let slot = self.slots.get(entity.index as usize)?;
        if slot.generation == entity.generation {
            slot.node.as_ref()
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut Node> {
        let slot = self.slots.get_mut(entity.index as usize)?;
        if slot.generation == entity.generation {
            slot.node.as_mut()
        } else {
            None
        }
    }

    pub fn set_parent(&mut self, child: Entity, parent: Option<Entity>) {
        if Some(child) == parent {
            return;
        }
        if let Some(node) = self.get_mut(child) {
            node.parent = parent;
        }
    }

    /// Computes the world-space 4x4 matrix by walking up the parent chain (guarded against cycles).
    pub fn world_matrix(&self, entity: Entity) -> Option<Mat4> {
        let mut chain = Vec::with_capacity(8);
        let mut current = Some(entity);
        let mut depth = 0;

        while let Some(e) = current {
            if depth >= 32 {
                break;
            }
            let node = self.get(e)?;
            chain.push(node.transform.to_matrix());
            current = node.parent;
            depth += 1;
        }

        let mut acc = Mat4::IDENTITY;
        for m in chain.into_iter().rev() {
            acc *= m;
        }
        Some(acc)
    }

    /// Collects all visible mesh entities with their world-space transforms for rendering.
    pub fn collect_draw_items(&self) -> Vec<DrawItem> {
        let mut items = Vec::with_capacity(self.slots.len());
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(node) = &slot.node {
                if !node.visible {
                    continue;
                }
                if let Some(mesh) = node.mesh {
                    let entity = Entity {
                        index: idx as u32,
                        generation: slot.generation,
                    };
                    if let Some(world_matrix) = self.world_matrix(entity) {
                        items.push(DrawItem {
                            entity,
                            mesh,
                            world_matrix,
                            material: node.material,
                        });
                    }
                }
            }
        }
        items
    }

    pub fn entity_count(&self) -> usize {
        self.slots.iter().filter(|s| s.node.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_math::Vec3;

    #[test]
    fn parent_child_world_transform() {
        let mut scene = Scene::new();
        let parent = scene.spawn("parent", Transform::from_xyz(10.0, 0.0, 0.0));
        let child = scene.spawn("child", Transform::from_xyz(0.0, 5.0, 0.0));
        scene.set_parent(child, Some(parent));

        let world = scene.world_matrix(child).unwrap();
        let pos = world.transform_point3(Vec3::ZERO);
        assert!((pos - Vec3::new(10.0, 5.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn generational_despawn_invalidates_old_handle() {
        let mut scene = Scene::new();
        let a = scene.spawn("a", Transform::IDENTITY);
        assert!(scene.despawn(a));
        assert!(scene.get(a).is_none());

        let b = scene.spawn("b", Transform::IDENTITY);
        assert_eq!(a.index, b.index);
        assert_ne!(a.generation, b.generation);
        assert!(scene.get(a).is_none());
        assert!(scene.get(b).is_some());
    }
}
