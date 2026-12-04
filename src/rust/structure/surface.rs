//! Point clouds on the solvent accessible and the solvent excluded surface of a molecule.
//!
//! Both surfaces are defined by a spherical probe that touches the atoms of the molecule
//! without overlapping any of them:
//! The solvent accessible surface comprises all admissible positions of the probe center,
//! whereas the solvent excluded surface is the boundary of the volume the probe cannot
//! enter.
//! Hence, each point ``x`` with normal ``n`` on the solvent excluded surface corresponds
//! to the point ``x + probe_radius * n`` on the solvent accessible surface.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::f32::consts::PI;

use crate::structure::celllist::{CellList, Radius};
use crate::structure::util::{distance_squared, extract_coord};
use crate::util::check_signals_periodically;

type Vector = [f32; 3];
/// The surface point coordinates, their normals and the atom index for each point.
type SurfaceArrays<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
);

/// The index given to surface points, that do not belong to a single atom.
const REENTRANT_INDEX: i64 = -1;
/// A reentrant point is only removed, if it is closer to the center of another probe
/// than the probe radius reduced by this fraction.
/// This keeps the points at the boundary between two adjacent surface patches,
/// which are exactly one probe radius away from the neighboring probe.
const CUSP_TOLERANCE: f32 = 1e-3;
/// The minimum cell size of the cell list for the probes.
/// It prevents an excessive number of cells for small probe radii.
const MIN_PROBE_CELL_SIZE: f32 = 1.0;

/// Calculate points on the Solvent Accessible Surface (SAS) of a molecule.
///
/// Parameters
/// ----------
/// coord
///     Coordinates of all atoms.
/// radii
///     VdW radius for each atom.
/// probe_radius
///     The radius of the solvent probe.
/// sphere_points
///     Maps a sphere radius to points on the surface of a unit sphere.
///     For each atom the points with the radius closest to the atom radius
///     plus the probe radius are used.
/// mask
///     Boolean mask indicating which atoms to calculate surface points for.
///     The other atoms are only able to occlude the surface.
///
/// Returns
/// -------
/// coord
///     The coordinates of the surface points.
/// normals
///     The outward pointing normal vector for each surface point.
/// index
///     The index of the atom each surface point belongs to.
#[pyfunction]
pub fn solvent_accessible_surface<'py>(
    py: Python<'py>,
    coord: PyReadonlyArray2<'py, f32>,
    radii: PyReadonlyArray1<'py, f32>,
    probe_radius: f32,
    sphere_points: &Bound<'py, PyDict>,
    mask: PyReadonlyArray1<'py, bool>,
) -> PyResult<SurfaceArrays<'py>> {
    let molecule = Molecule::new(coord, radii, probe_radius, mask)?;
    let sphere_points = SpherePoints::new(sphere_points)?;

    let mut surface = Surface::default();
    let mut neighbors: Vec<Occluder> = Vec::new();
    for atom in molecule.masked_atoms() {
        molecule.find_neighbors(py, atom, &mut neighbors)?;
        let radius = molecule.expanded_radii[atom];
        add_atom_points(
            &mut surface,
            &molecule,
            atom,
            radius,
            sphere_points.get(radius),
            &neighbors,
        );
        check_signals_periodically(py, atom)?;
    }
    surface.into_arrays(py)
}

/// Calculate points on the Solvent Excluded Surface (SES) of a molecule.
///
/// The surface consists of three types of patches, depending on the number of atoms the
/// probe touches simultaneously:
///
/// - *contact* - The probe touches a single atom.
///   The patch is the part of the atom sphere, that the probe is able to touch.
/// - *toroidal* - The probe touches two atoms, while rolling around the axis
///   connecting them.
///   The patch is the saddle-shaped part of the probe sphere between the two contact
///   points.
/// - *concave* - The probe touches three atoms and is therefore fixed.
///   The patch is the spherical triangle on the probe sphere spanned by the three
///   contact points.
///
/// The toroidal and concave patches are jointly called *reentrant* surface.
///
/// Parameters
/// ----------
/// coord
///     Coordinates of all atoms.
/// radii
///     VdW radius for each atom.
/// probe_radius
///     The radius of the solvent probe.
/// sphere_points
///     Maps a sphere radius to points on the surface of a unit sphere.
///     For each atom the points with the radius closest to the atom radius are used.
///     Likewise, the points for the concave patches are those with the radius closest
///     to the probe radius.
/// mask
///     Boolean mask indicating which atoms to calculate surface points for.
///     The other atoms are only able to occlude the surface.
///     A reentrant surface patch is included, if at least one of the atoms touched by
///     the probe is selected.
///
/// Returns
/// -------
/// coord
///     The coordinates of the surface points.
/// normals
///     The outward pointing normal vector for each surface point.
/// index
///     The index of the atom each surface point belongs to.
///     Points on the reentrant surface have the index ``-1``.
#[pyfunction]
pub fn solvent_excluded_surface<'py>(
    py: Python<'py>,
    coord: PyReadonlyArray2<'py, f32>,
    radii: PyReadonlyArray1<'py, f32>,
    probe_radius: f32,
    sphere_points: &Bound<'py, PyDict>,
    mask: PyReadonlyArray1<'py, bool>,
) -> PyResult<SurfaceArrays<'py>> {
    let molecule = Molecule::new(coord, radii, probe_radius, mask)?;
    let sphere_points = SpherePoints::new(sphere_points)?;
    let probe_points = sphere_points.get(probe_radius);

    let mut surface = Surface::default();
    let mut reentrant_surface = Surface::default();
    // The centers of all probes that touch three atoms
    let mut probes: Vec<Vector> = Vec::new();
    let mut neighbors: Vec<Occluder> = Vec::new();
    // The atoms whose expanded spheres intersect those of both atoms of a pair
    let mut common_neighbors: Vec<Occluder> = Vec::new();
    for atom_i in molecule.masked_atoms() {
        molecule.find_neighbors(py, atom_i, &mut neighbors)?;
        let radius_i = molecule.radii[atom_i];
        let points_i = sphere_points.get(radius_i);
        add_atom_points(
            &mut surface,
            &molecule,
            atom_i,
            radius_i,
            points_i,
            &neighbors,
        );

        for neighbor_j in &neighbors {
            let atom_j = neighbor_j.index;
            if !molecule.is_first_masked(atom_i, atom_j) {
                // The pair is handled, when the other atom is the central one
                continue;
            }
            let Some(ring) = Ring::new(&molecule, atom_i, atom_j) else {
                continue;
            };
            common_neighbors.clear();
            common_neighbors.extend(
                neighbors
                    .iter()
                    .filter(|n| n.index != atom_j && molecule.is_adjacent(n.index, atom_j)),
            );

            // The point density of the saddle is adopted from the two atoms it connects
            let radius_j = molecule.radii[atom_j];
            let density = (point_density(points_i.len(), radius_i)
                * point_density(sphere_points.get(radius_j).len(), radius_j))
            .sqrt();
            add_toroidal_points(
                &mut reentrant_surface,
                &ring,
                probe_radius,
                1.0 / density.sqrt(),
                &common_neighbors,
            );

            for neighbor_k in &common_neighbors {
                let atom_k = neighbor_k.index;
                if atom_k < atom_j || !molecule.is_first_masked(atom_i, atom_k) {
                    // Avoid handling the same triplet of atoms multiple times
                    continue;
                }
                let atoms = [atom_i, atom_j, atom_k];
                let atom_coord = atoms.map(|atom| molecule.coord[atom]);
                let Some(centers) =
                    probe_centers(atom_coord, atoms.map(|atom| molecule.expanded_radii[atom]))
                else {
                    continue;
                };
                for center in centers {
                    let is_occluded = common_neighbors.iter().any(|n| {
                        n.index != atom_k && distance_squared(center, n.coord) < n.radius_sq
                    });
                    if is_occluded {
                        continue;
                    }
                    probes.push(center);
                    add_concave_points(
                        &mut reentrant_surface,
                        center,
                        atom_coord,
                        probe_radius,
                        probe_points,
                    );
                }
            }
        }
        check_signals_periodically(py, atom_i)?;
    }

    surface.extend(remove_cusps(py, reentrant_surface, probes, probe_radius)?);
    surface.into_arrays(py)
}

/// A sphere that a probe center must not enter: An atom expanded by the probe radius.
#[derive(Clone, Copy)]
struct Occluder {
    /// The index of the atom.
    index: usize,
    /// The center of the atom.
    coord: Vector,
    /// The squared radius of the atom expanded by the probe radius.
    radius_sq: f32,
}

/// The atoms a surface is calculated for.
struct Molecule {
    coord: Vec<Vector>,
    /// The VdW radius of each atom.
    radii: Vec<f32>,
    /// The VdW radius of each atom plus the probe radius.
    /// A probe touches an atom, if its center has this distance to the atom center.
    expanded_radii: Vec<f32>,
    max_expanded_radius: f32,
    /// The atoms to calculate surface points for.
    mask: Vec<bool>,
    cell_list: CellList,
}

impl Molecule {
    fn new(
        coord: PyReadonlyArray2<f32>,
        radii: PyReadonlyArray1<f32>,
        probe_radius: f32,
        mask: PyReadonlyArray1<bool>,
    ) -> PyResult<Self> {
        let coord = extract_coord(coord)?;
        let radii = radii.as_slice()?.to_vec();
        let mask = mask.as_slice()?.to_vec();
        if coord.is_empty() {
            return Err(exceptions::PyValueError::new_err("No atoms were given"));
        }
        if radii.len() != coord.len() {
            return Err(exceptions::PyIndexError::new_err(format!(
                "{} radii were given for {} atoms",
                radii.len(),
                coord.len()
            )));
        }
        if mask.len() != coord.len() {
            return Err(exceptions::PyIndexError::new_err(format!(
                "Mask has length {}, but {} atoms were given",
                mask.len(),
                coord.len()
            )));
        }
        if !(probe_radius.is_finite() && probe_radius >= 0.0) {
            return Err(exceptions::PyValueError::new_err(
                "The probe radius must be a non-negative number",
            ));
        }
        if !radii.iter().all(|r| r.is_finite() && *r > 0.0) {
            return Err(exceptions::PyValueError::new_err(
                "The atom radii must be positive numbers",
            ));
        }

        let expanded_radii: Vec<f32> = radii.iter().map(|r| r + probe_radius).collect();
        let max_expanded_radius = expanded_radii.iter().cloned().fold(0.0f32, f32::max);
        // The cell size is as large as the maximum distance where two expanded atoms
        // can intersect.
        // Therefore, intersecting atoms are always in the same or adjacent cell.
        let cell_list = CellList::new(
            coord.clone(),
            2.0 * max_expanded_radius,
            None,
            None,
            coord.len(),
        )?;

        Ok(Molecule {
            coord,
            radii,
            expanded_radii,
            max_expanded_radius,
            mask,
            cell_list,
        })
    }

    /// Iterate over the indices of atoms to calculate surface points for.
    fn masked_atoms(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.coord.len()).filter(move |atom| self.mask[*atom])
    }

    /// Check whether a probe is able to touch both atoms simultaneously,
    /// i.e. their expanded spheres intersect.
    fn is_adjacent(&self, atom_i: usize, atom_j: usize) -> bool {
        distance_squared(self.coord[atom_i], self.coord[atom_j])
            < (self.expanded_radii[atom_i] + self.expanded_radii[atom_j]).powi(2)
    }

    /// Check whether surface patches shared by the two atoms are handled, when `atom`
    /// is the central atom: This is the case, if `other` is not a central atom itself
    /// or comes later.
    /// In consequence, each shared patch is handled exactly once.
    fn is_first_masked(&self, atom: usize, other: usize) -> bool {
        !self.mask[other] || other > atom
    }

    /// Find the atoms that are able to occlude a probe touching the given atom.
    /// The given buffer is overwritten with the result.
    fn find_neighbors(
        &self,
        py: Python<'_>,
        atom: usize,
        neighbors: &mut Vec<Occluder>,
    ) -> PyResult<()> {
        let candidates = self.cell_list.get_atoms_from_slice(
            py,
            &[self.coord[atom]],
            &Radius::Single(self.expanded_radii[atom] + self.max_expanded_radius),
        )?;
        neighbors.clear();
        neighbors.extend(
            candidates
                .iter()
                .map(|[_, neighbor]| *neighbor)
                .filter(|neighbor| *neighbor != atom && self.is_adjacent(atom, *neighbor))
                .map(|neighbor| Occluder {
                    index: neighbor,
                    coord: self.coord[neighbor],
                    radius_sq: self.expanded_radii[neighbor].powi(2),
                }),
        );
        Ok(())
    }
}

/// Sets of points on the unit sphere, each one intended for spheres of a certain radius.
struct SpherePoints {
    /// The sphere radius for each point set in ascending order.
    radii: Vec<f32>,
    points: Vec<Vec<Vector>>,
}

impl SpherePoints {
    fn new(sphere_points: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut point_sets: Vec<(f32, Vec<Vector>)> = Vec::with_capacity(sphere_points.len());
        for (radius, points) in sphere_points.iter() {
            point_sets.push((
                radius.extract()?,
                extract_coord(points.extract::<PyReadonlyArray2<f32>>()?)?,
            ));
        }
        if point_sets.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "No sphere points were given",
            ));
        }
        point_sets.sort_by(|(radius_1, _), (radius_2, _)| radius_1.total_cmp(radius_2));
        let (radii, points) = point_sets.into_iter().unzip();
        Ok(SpherePoints { radii, points })
    }

    /// Get the points for the sphere radius, that is closest to the given one.
    fn get(&self, radius: f32) -> &[Vector] {
        let upper = self.radii.partition_point(|r| *r < radius);
        let index = if upper == 0 {
            0
        } else if upper == self.radii.len()
            || radius - self.radii[upper - 1] <= self.radii[upper] - radius
        {
            upper - 1
        } else {
            upper
        };
        &self.points[index]
    }
}

/// The growing point cloud of a surface.
#[derive(Default)]
struct Surface {
    coord: Vec<Vector>,
    normals: Vec<Vector>,
    index: Vec<i64>,
}

impl Surface {
    fn push(&mut self, coord: Vector, normal: Vector, index: i64) {
        self.coord.push(coord);
        self.normals.push(normal);
        self.index.push(index);
    }

    fn extend(&mut self, other: Surface) {
        self.coord.extend(other.coord);
        self.normals.extend(other.normals);
        self.index.extend(other.index);
    }

    fn into_arrays(self, py: Python<'_>) -> PyResult<SurfaceArrays<'_>> {
        Ok((
            into_coord_array(py, self.coord),
            into_coord_array(py, self.normals),
            self.index.into_pyarray(py),
        ))
    }
}

fn into_coord_array(py: Python<'_>, coord: Vec<Vector>) -> Bound<'_, PyArray2<f32>> {
    let n_points = coord.len();
    Array2::from_shape_vec((n_points, 3), coord.into_iter().flatten().collect())
        .expect("Vector size matches the shape")
        .into_pyarray(py)
}

/// Check whether a probe at the given position overlaps with any of the given atoms.
///
/// As consecutively checked probes are usually occluded by the same atom,
/// the index of the last occluding atom is cached in `last_hit`.
#[inline(always)]
fn is_occluded(center: Vector, occluders: &[Occluder], last_hit: &mut usize) -> bool {
    if let Some(occluder) = occluders.get(*last_hit) {
        if distance_squared(center, occluder.coord) < occluder.radius_sq {
            return true;
        }
    }
    for (i, occluder) in occluders.iter().enumerate() {
        if distance_squared(center, occluder.coord) < occluder.radius_sq {
            *last_hit = i;
            return true;
        }
    }
    false
}

/// The number of points per area, if a sphere with the given radius is covered
/// with the given number of points.
fn point_density(n_points: usize, radius: f32) -> f32 {
    n_points as f32 / (4.0 * PI * radius.powi(2))
}

/// Add points on the sphere with the given `point_radius` around an atom to the surface,
/// if a probe touching the atom in direction of the respective point does not overlap
/// with any neighboring atom.
///
/// Hence, the solvent accessible surface is obtained with the expanded atom radius as
/// `point_radius` and the contact patch of the solvent excluded surface with the
/// VdW radius.
fn add_atom_points(
    surface: &mut Surface,
    molecule: &Molecule,
    atom: usize,
    point_radius: f32,
    sphere_points: &[Vector],
    neighbors: &[Occluder],
) {
    let center = molecule.coord[atom];
    let expanded_radius = molecule.expanded_radii[atom];
    let mut last_hit = 0;
    for point in sphere_points {
        let probe = add(center, scale(*point, expanded_radius));
        if !is_occluded(probe, neighbors, &mut last_hit) {
            surface.push(
                add(center, scale(*point, point_radius)),
                *point,
                atom as i64,
            );
        }
    }
}

/// The circle of positions, where the center of a probe touches two atoms simultaneously.
struct Ring {
    center: Vector,
    radius: f32,
    /// The unit vector pointing from the first to the second atom.
    axis: Vector,
    /// Two orthogonal unit vectors spanning the plane of the ring.
    basis: [Vector; 2],
    /// A probe on the ring touches the two atoms at these angles:
    /// The angle is measured in the plane containing the axis and the probe center,
    /// starting at the direction from the probe center to the axis and increasing in
    /// direction of the second atom.
    contact_angles: [f32; 2],
}

impl Ring {
    /// Returns `None`, if there is no position where a probe touches both atoms.
    fn new(molecule: &Molecule, atom_i: usize, atom_j: usize) -> Option<Self> {
        let radius_i = molecule.expanded_radii[atom_i];
        let radius_j = molecule.expanded_radii[atom_j];
        let difference = sub(molecule.coord[atom_j], molecule.coord[atom_i]);
        let distance = norm(difference);
        if distance == 0.0 {
            return None;
        }
        let axis = scale(difference, 1.0 / distance);
        // The signed distance of the ring plane from the first atom along the axis
        let offset = (distance.powi(2) + radius_i.powi(2) - radius_j.powi(2)) / (2.0 * distance);
        let radius_sq = radius_i.powi(2) - offset.powi(2);
        if radius_sq <= 0.0 {
            // One expanded atom lies completely within the other one
            return None;
        }
        let radius = radius_sq.sqrt();
        Some(Ring {
            center: add(molecule.coord[atom_i], scale(axis, offset)),
            radius,
            axis,
            basis: orthogonal_basis(axis),
            contact_angles: [(-offset).atan2(radius), (distance - offset).atan2(radius)],
        })
    }

    /// Get the unit vector pointing from the ring center to the ring position at the
    /// given angle.
    fn direction(&self, angle: f32) -> Vector {
        let (sin, cos) = angle.sin_cos();
        add(scale(self.basis[0], cos), scale(self.basis[1], sin))
    }
}

/// Add the points on the saddle-shaped surface patch between two atoms.
///
/// The patch is covered row by row, where each row is a circle around the ring axis,
/// to obtain an approximately uniform distance of `spacing` between adjacent points.
fn add_toroidal_points(
    surface: &mut Surface,
    ring: &Ring,
    probe_radius: f32,
    spacing: f32,
    occluders: &[Occluder],
) {
    let [start_angle, end_angle] = ring.contact_angles;
    let n_rows = ((end_angle - start_angle) * probe_radius / spacing).round() as usize;
    let mut last_hit = 0;
    for row in 0..n_rows {
        let contact_angle =
            start_angle + (row as f32 + 0.5) / n_rows as f32 * (end_angle - start_angle);
        let (sin, cos) = contact_angle.sin_cos();
        // The distance of the points in this row from the ring axis
        let row_radius = ring.radius - probe_radius * cos;
        if row_radius <= 0.0 {
            // The probe is larger than the ring:
            // Its surface reaches across the ring axis, where it would lie within the
            // probe on the opposite position of the ring
            continue;
        }
        let n_points = (2.0 * PI * row_radius / spacing).round() as usize;
        // Shift every second row to avoid that points of adjacent rows are aligned
        let shift = 0.5 * (row % 2) as f32;
        for i in 0..n_points {
            let direction = ring.direction(2.0 * PI * (i as f32 + shift) / n_points as f32);
            let probe = add(ring.center, scale(direction, ring.radius));
            if is_occluded(probe, occluders, &mut last_hit) {
                continue;
            }
            // The normal points from the surface to the probe center
            let normal = sub(scale(direction, cos), scale(ring.axis, sin));
            surface.push(
                sub(probe, scale(normal, probe_radius)),
                normal,
                REENTRANT_INDEX,
            );
        }
    }
}

/// Find the two positions, where the center of a probe touches three atoms
/// simultaneously, i.e. the intersections of the three expanded atom spheres.
///
/// Returns `None`, if there are no such positions.
fn probe_centers(coord: [Vector; 3], expanded_radii: [f32; 3]) -> Option<[Vector; 2]> {
    // Set up a coordinate system, where the first atom is in the origin,
    // the second atom is on the x-axis and the third atom is in the xy-plane
    let difference_j = sub(coord[1], coord[0]);
    let difference_k = sub(coord[2], coord[0]);
    let x_j = norm(difference_j);
    if x_j == 0.0 {
        return None;
    }
    let x_axis = scale(difference_j, 1.0 / x_j);
    let x_k = dot(x_axis, difference_k);
    let in_plane = sub(difference_k, scale(x_axis, x_k));
    let y_k = norm(in_plane);
    if y_k < f32::EPSILON * x_j {
        // The atoms are collinear
        return None;
    }
    let y_axis = scale(in_plane, 1.0 / y_k);
    let z_axis = cross(x_axis, y_axis);

    let [radius_i_sq, radius_j_sq, radius_k_sq] = expanded_radii.map(|radius| radius.powi(2));
    let x = (radius_i_sq - radius_j_sq + x_j.powi(2)) / (2.0 * x_j);
    let y = (radius_i_sq - radius_k_sq + x_k.powi(2) + y_k.powi(2)) / (2.0 * y_k) - x * x_k / y_k;
    let z_sq = radius_i_sq - x.powi(2) - y.powi(2);
    if z_sq <= 0.0 {
        // The three expanded atoms have no common intersection
        return None;
    }
    let z = z_sq.sqrt();

    let base = add(coord[0], add(scale(x_axis, x), scale(y_axis, y)));
    Some([add(base, scale(z_axis, z)), sub(base, scale(z_axis, z))])
}

/// Add the points on the spherical triangle, where a probe touching three atoms faces
/// the atoms.
fn add_concave_points(
    surface: &mut Surface,
    probe: Vector,
    atom_coord: [Vector; 3],
    probe_radius: f32,
    sphere_points: &[Vector],
) {
    // The corners of the triangle
    let directions = atom_coord.map(|coord| normalize(sub(coord, probe)));
    // The triangle is enclosed by three planes through the probe center,
    // each of them containing two corners with its normal facing the third one
    let planes = [(0, 1, 2), (1, 2, 0), (2, 0, 1)].map(|(i, j, k)| {
        let plane = cross(directions[i], directions[j]);
        if dot(plane, directions[k]) < 0.0 {
            scale(plane, -1.0)
        } else {
            plane
        }
    });
    for point in sphere_points {
        if planes.iter().all(|plane| dot(*plane, *point) > 0.0) {
            surface.push(
                add(probe, scale(*point, probe_radius)),
                scale(*point, -1.0),
                REENTRANT_INDEX,
            );
        }
    }
}

/// Remove points from the reentrant surface that lie inside another probe.
///
/// This happens where probes at adjacent positions overlap:
/// There the surface patches intersect each other and the parts beyond the intersection
/// are not part of the surface.
/// Only overlaps with the given probes are considered.
fn remove_cusps(
    py: Python<'_>,
    surface: Surface,
    probes: Vec<Vector>,
    probe_radius: f32,
) -> PyResult<Surface> {
    if probes.is_empty() || surface.coord.is_empty() {
        return Ok(surface);
    }
    let n_probes = probes.len();
    let cell_list = CellList::new(
        probes,
        probe_radius.max(MIN_PROBE_CELL_SIZE),
        None,
        None,
        n_probes,
    )?;
    let mut is_inside_probe = vec![false; surface.coord.len()];
    for [point, _] in cell_list.get_atoms_from_slice(
        py,
        &surface.coord,
        &Radius::Single(probe_radius * (1.0 - CUSP_TOLERANCE)),
    )? {
        is_inside_probe[point] = true;
    }

    let mut cleaned_surface = Surface::default();
    for (point, is_inside) in is_inside_probe.into_iter().enumerate() {
        if !is_inside {
            cleaned_surface.push(
                surface.coord[point],
                surface.normals[point],
                surface.index[point],
            );
        }
    }
    Ok(cleaned_surface)
}

/// Get two unit vectors, that are orthogonal to the given unit vector and to each other.
fn orthogonal_basis(axis: Vector) -> [Vector; 2] {
    // Use the coordinate axis that deviates most from the given axis as starting point
    let mut reference = [0.0; 3];
    let smallest_component = (0..3)
        .min_by(|i, j| axis[*i].abs().total_cmp(&axis[*j].abs()))
        .unwrap();
    reference[smallest_component] = 1.0;
    let first = normalize(cross(axis, reference));
    [first, cross(axis, first)]
}

#[inline(always)]
fn add(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn sub(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn scale(a: Vector, factor: f32) -> Vector {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

#[inline(always)]
fn dot(a: Vector, b: Vector) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn norm(a: Vector) -> f32 {
    dot(a, a).sqrt()
}

#[inline(always)]
fn normalize(a: Vector) -> Vector {
    scale(a, 1.0 / norm(a))
}
