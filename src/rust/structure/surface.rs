//! Point clouds on the solvent accessible and the solvent excluded surface of a molecule
//! and the solvent accessible surface area.
//!
//! Both surfaces are defined by a spherical probe that touches the atoms of the molecule
//! without overlapping any of them:
//! The solvent accessible surface comprises all admissible positions of the probe center,
//! whereas the solvent excluded surface is the boundary of the volume the probe cannot
//! enter.
//! Hence, each point ``x`` with normal ``n`` on the solvent excluded surface corresponds
//! to the point ``x + probe_radius * n`` on the solvent accessible surface.
//!
//! For this purpose an atom is merely a sphere, hence the tooling in this module
//! operates on spheres.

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
/// The surface point coordinates, their normals and the sphere index for each point.
type SurfaceArrays<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
);

/// The index given to surface points, that do not belong to a single sphere.
const REENTRANT_INDEX: i64 = -1;
/// A reentrant point is only removed, if it is closer to the center of another probe
/// than the probe radius reduced by this fraction.
/// This keeps the points at the boundary between two adjacent surface patches,
/// which are exactly one probe radius away from the neighboring probe.
const CUSP_TOLERANCE: f32 = 1e-4;
/// A probe is considered to touch a sphere, if the distance between their surfaces
/// is smaller than this value.
/// A probe that touches three spheres, may touch additional spheres, whereas such a
/// position is not valid for a probe that touches two spheres.
const CONTACT_TOLERANCE: f32 = 1e-4;
/// Probes that touch three spheres are considered to be the same probe touching more
/// than three spheres, if their centers are closer to each other than this distance.
const PROBE_MERGE_DISTANCE: f32 = 1e-3;
/// The minimum cell size of the cell list for the probes.
/// It prevents an excessive number of cells for small probe radii.
const MIN_PROBE_CELL_SIZE: f32 = 1.0;

/// A volume that a probe center must not enter: A sphere expanded by the probe radius.
#[derive(Clone, Copy)]
struct Occluder {
    /// The index of the sphere.
    index: usize,
    /// The center of the sphere.
    center: Vector,
    /// The squared radius of the sphere expanded by the probe radius.
    radius_sq: f32,
}

/// The spheres a probe rolls over.
struct SphereCollection {
    centers: Vec<Vector>,
    radii: Vec<f32>,
    /// The radius of each sphere plus the probe radius.
    /// A probe touches a sphere, if its center has this distance to the sphere center.
    expanded_radii: Vec<f32>,
    max_expanded_radius: f32,
    /// The spheres to calculate the surface for.
    mask: Vec<bool>,
    cell_list: CellList,
}

impl SphereCollection {
    fn new(
        centers: PyReadonlyArray2<f32>,
        radii: PyReadonlyArray1<f32>,
        probe_radius: f32,
        mask: PyReadonlyArray1<bool>,
    ) -> PyResult<Self> {
        let centers = extract_coord(centers)?;
        let radii = radii.as_slice()?.to_vec();
        let mask = mask.as_slice()?.to_vec();
        // The spheres are the atoms given by the user
        if centers.is_empty() {
            return Err(exceptions::PyValueError::new_err("No atoms were given"));
        }
        if radii.len() != centers.len() {
            return Err(exceptions::PyIndexError::new_err(format!(
                "{} radii were given for {} atoms",
                radii.len(),
                centers.len()
            )));
        }
        if mask.len() != centers.len() {
            return Err(exceptions::PyIndexError::new_err(format!(
                "Mask has length {}, but {} atoms were given",
                mask.len(),
                centers.len()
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
        // The cell size is as large as the maximum distance where two expanded spheres
        // can intersect.
        // Therefore, intersecting spheres are always in the same or adjacent cell.
        let cell_list = CellList::new(
            centers.clone(),
            2.0 * max_expanded_radius,
            None,
            None,
            centers.len(),
        )?;

        Ok(SphereCollection {
            centers,
            radii,
            expanded_radii,
            max_expanded_radius,
            mask,
            cell_list,
        })
    }

    /// Iterate over the indices of the spheres to calculate the surface for.
    fn masked(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.centers.len()).filter(move |sphere| self.mask[*sphere])
    }

    /// Check whether a probe is able to touch both spheres simultaneously,
    /// i.e. the expanded spheres intersect.
    fn is_adjacent(&self, sphere_i: usize, sphere_j: usize) -> bool {
        distance_squared(self.centers[sphere_i], self.centers[sphere_j])
            < (self.expanded_radii[sphere_i] + self.expanded_radii[sphere_j]).powi(2)
    }

    /// Check whether surface patches shared by the two spheres are handled, when
    /// `sphere` is the central one: This is the case, if `other` is not masked or
    /// comes later.
    /// In consequence, each shared patch is handled exactly once.
    fn is_first_masked(&self, sphere: usize, other: usize) -> bool {
        !self.mask[other] || other > sphere
    }

    /// Find the spheres that are able to occlude a probe touching the given sphere.
    /// The given buffer is overwritten with the result.
    fn find_neighbors(
        &self,
        py: Python<'_>,
        sphere: usize,
        neighbors: &mut Vec<Occluder>,
    ) -> PyResult<()> {
        let candidates = self.cell_list.get_atoms_from_slice(
            py,
            &[self.centers[sphere]],
            &Radius::Single(self.expanded_radii[sphere] + self.max_expanded_radius),
        )?;
        neighbors.clear();
        neighbors.extend(
            candidates
                .iter()
                .map(|[_, neighbor]| *neighbor)
                .filter(|neighbor| *neighbor != sphere && self.is_adjacent(sphere, *neighbor))
                .map(|neighbor| Occluder {
                    index: neighbor,
                    center: self.centers[neighbor],
                    radius_sq: self.expanded_radii[neighbor].powi(2),
                }),
        );
        Ok(())
    }

    /// Iterate over those of the given points on the unit sphere, where a probe touching
    /// the given sphere in direction of the point does not overlap with any of the
    /// neighboring spheres.
    fn accessible_points<'a>(
        &self,
        sphere: usize,
        sphere_points: &'a [Vector],
        neighbors: &'a [Occluder],
    ) -> impl Iterator<Item = Vector> + 'a {
        let center = self.centers[sphere];
        let expanded_radius = self.expanded_radii[sphere];
        let mut last_hit = 0;
        sphere_points.iter().copied().filter(move |point| {
            let probe = add(center, scale(*point, expanded_radius));
            !is_occluded(probe, neighbors, &mut last_hit)
        })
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

/// The circle of positions, where the center of a probe touches two spheres
/// simultaneously.
struct Ring {
    center: Vector,
    radius: f32,
    /// The unit vector pointing from the first to the second sphere.
    axis: Vector,
    /// Two orthogonal unit vectors spanning the plane of the ring.
    basis: [Vector; 2],
    /// A probe on the ring touches the two spheres at these angles:
    /// The angle is measured in the plane containing the axis and the probe center,
    /// starting at the direction from the probe center to the axis and increasing in
    /// direction of the second sphere.
    contact_angles: [f32; 2],
}

impl Ring {
    /// Returns `None`, if there is no position where a probe touches both spheres.
    fn new(spheres: &SphereCollection, sphere_i: usize, sphere_j: usize) -> Option<Self> {
        let radius_i = spheres.expanded_radii[sphere_i];
        let radius_j = spheres.expanded_radii[sphere_j];
        let difference = sub(spheres.centers[sphere_j], spheres.centers[sphere_i]);
        let distance = norm(difference);
        if distance == 0.0 {
            return None;
        }
        let axis = scale(difference, 1.0 / distance);
        // The signed distance of the ring plane from the first sphere along the axis
        let offset = (distance.powi(2) + radius_i.powi(2) - radius_j.powi(2)) / (2.0 * distance);
        let radius_sq = radius_i.powi(2) - offset.powi(2);
        if radius_sq <= 0.0 {
            // One expanded sphere lies completely within the other one
            return None;
        }
        let radius = radius_sq.sqrt();
        Some(Ring {
            center: add(spheres.centers[sphere_i], scale(axis, offset)),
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

/// A probe at a position, where it touches three spheres simultaneously.
struct FixedProbe {
    center: Vector,
    /// The centers of the touched spheres.
    contacts: [Vector; 3],
}

impl FixedProbe {
    /// Get the normals of the three planes that enclose the spherical triangle on the
    /// probe between the three contact points.
    /// Each plane contains the probe center and two contact points, and its normal
    /// faces the third one.
    fn triangle_planes(&self) -> [Vector; 3] {
        // The corners of the triangle
        let directions = self
            .contacts
            .map(|contact| normalize(sub(contact, self.center)));
        [(0, 1, 2), (1, 2, 0), (2, 0, 1)].map(|(i, j, k)| {
            let plane = cross(directions[i], directions[j]);
            if dot(plane, directions[k]) < 0.0 {
                scale(plane, -1.0)
            } else {
                plane
            }
        })
    }
}

/// Calculate the Solvent Accessible Surface Area (SASA) using the Shrake-Rupley algorithm.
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
///     Points on the surface of a unit sphere.
/// mask
///     Boolean mask indicating which atoms to calculate the SASA for.
///     The other atoms are only able to occlude the surface.
///
/// Returns
/// -------
/// sasa
///     Atom-wise SASA. NaN for atoms where the SASA was not calculated.
#[pyfunction]
pub fn sasa<'py>(
    py: Python<'py>,
    coord: PyReadonlyArray2<'py, f32>,
    radii: PyReadonlyArray1<'py, f32>,
    probe_radius: f32,
    sphere_points: PyReadonlyArray2<'py, f32>,
    mask: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let spheres = SphereCollection::new(coord, radii, probe_radius, mask)?;
    let sphere_points = extract_coord(sphere_points)?;
    // The area a single point represents on a unit sphere
    let area_per_point = 4.0 * PI / (sphere_points.len() as f32);

    let mut sasa: Vec<f32> = vec![f32::NAN; spheres.centers.len()];
    let mut neighbors: Vec<Occluder> = Vec::new();
    for sphere in spheres.masked() {
        spheres.find_neighbors(py, sphere, &mut neighbors)?;
        let n_accessible = spheres
            .accessible_points(sphere, &sphere_points, &neighbors)
            .count();
        sasa[sphere] =
            area_per_point * (n_accessible as f32) * spheres.expanded_radii[sphere].powi(2);
        check_signals_periodically(py, sphere)?;
    }
    Ok(sasa.into_pyarray(py))
}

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
    let spheres = SphereCollection::new(coord, radii, probe_radius, mask)?;
    let sphere_points = SpherePoints::new(sphere_points)?;

    let mut surface = Surface::default();
    let mut neighbors: Vec<Occluder> = Vec::new();
    for sphere in spheres.masked() {
        spheres.find_neighbors(py, sphere, &mut neighbors)?;
        let radius = spheres.expanded_radii[sphere];
        add_sphere_points(
            &mut surface,
            &spheres,
            sphere,
            radius,
            sphere_points.get(radius),
            &neighbors,
        );
        check_signals_periodically(py, sphere)?;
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
///   If the probe touches more than three atoms, the patch is the spherical polygon
///   spanned by all contact points.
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
    let spheres = SphereCollection::new(coord, radii, probe_radius, mask)?;
    let sphere_points = SpherePoints::new(sphere_points)?;
    let probe_points = sphere_points.get(probe_radius);

    let mut surface = Surface::default();
    let mut toroidal_surface = Surface::default();
    let mut probes: Vec<FixedProbe> = Vec::new();
    let mut neighbors: Vec<Occluder> = Vec::new();
    // The spheres that are adjacent to both spheres of a pair
    let mut common_neighbors: Vec<Occluder> = Vec::new();
    for sphere_i in spheres.masked() {
        spheres.find_neighbors(py, sphere_i, &mut neighbors)?;
        let radius_i = spheres.radii[sphere_i];
        let points_i = sphere_points.get(radius_i);
        add_sphere_points(
            &mut surface,
            &spheres,
            sphere_i,
            radius_i,
            points_i,
            &neighbors,
        );

        for neighbor_j in &neighbors {
            let sphere_j = neighbor_j.index;
            if !spheres.is_first_masked(sphere_i, sphere_j) {
                // The pair is handled, when the other sphere is the central one
                continue;
            }
            let Some(ring) = Ring::new(&spheres, sphere_i, sphere_j) else {
                continue;
            };
            // A probe rolling around the two spheres stops, as soon as it touches
            // a third sphere
            common_neighbors.clear();
            common_neighbors.extend(
                neighbors
                    .iter()
                    .filter(|n| n.index != sphere_j && spheres.is_adjacent(n.index, sphere_j))
                    .map(|n| Occluder {
                        radius_sq: (spheres.expanded_radii[n.index] + CONTACT_TOLERANCE).powi(2),
                        ..*n
                    }),
            );

            // The point density of the saddle is adopted from the two spheres it connects
            let radius_j = spheres.radii[sphere_j];
            let density = (point_density(points_i.len(), radius_i)
                * point_density(sphere_points.get(radius_j).len(), radius_j))
            .sqrt();
            add_toroidal_points(
                &mut toroidal_surface,
                &ring,
                probe_radius,
                1.0 / density.sqrt(),
                &common_neighbors,
            );

            for neighbor_k in &common_neighbors {
                let sphere_k = neighbor_k.index;
                if sphere_k < sphere_j || !spheres.is_first_masked(sphere_i, sphere_k) {
                    // Avoid handling the same triplet of spheres multiple times
                    continue;
                }
                let triplet = [sphere_i, sphere_j, sphere_k];
                let centers = triplet.map(|sphere| spheres.centers[sphere]);
                let Some(probe_positions) = probe_centers(
                    centers,
                    triplet.map(|sphere| spheres.expanded_radii[sphere]),
                ) else {
                    continue;
                };
                for probe in probe_positions {
                    let is_occluded = common_neighbors.iter().any(|n| {
                        n.index != sphere_k
                            && distance_squared(probe, n.center)
                                < (spheres.expanded_radii[n.index] - CONTACT_TOLERANCE).powi(2)
                    });
                    if !is_occluded {
                        probes.push(FixedProbe {
                            center: probe,
                            contacts: centers,
                        });
                    }
                }
            }
        }
        check_signals_periodically(py, sphere_i)?;
    }

    if !probes.is_empty() {
        let positions: Vec<Vector> = probes.iter().map(|probe| probe.center).collect();
        let cell_list = CellList::new(
            positions.clone(),
            probe_radius.max(MIN_PROBE_CELL_SIZE),
            None,
            None,
            positions.len(),
        )?;
        let groups = group_coincident_probes(py, &positions, &cell_list)?;
        let mut concave_surface = Surface::default();
        let point_groups = add_concave_points(
            &mut concave_surface,
            &probes,
            &groups,
            probe_radius,
            probe_points,
        );
        toroidal_surface =
            remove_cusps(py, toroidal_surface, &cell_list, probe_radius, |_, _| true)?;
        // The probes of the same group form the concave patch of a point together
        concave_surface = remove_cusps(
            py,
            concave_surface,
            &cell_list,
            probe_radius,
            |point, probe| point_groups[point] != groups[probe],
        )?;
        surface.extend(concave_surface);
    }
    surface.extend(toroidal_surface);
    surface.into_arrays(py)
}

/// Convert positions into a NumPy array.
fn into_coord_array(py: Python<'_>, positions: Vec<Vector>) -> Bound<'_, PyArray2<f32>> {
    let n_points = positions.len();
    Array2::from_shape_vec((n_points, 3), positions.into_iter().flatten().collect())
        .expect("Number of values matches the shape")
        .into_pyarray(py)
}

/// Check whether a probe at the given position overlaps with any of the given spheres.
///
/// As consecutively checked probes are usually occluded by the same sphere,
/// the index of the last occluding sphere is cached in `last_hit`.
#[inline(always)]
fn is_occluded(center: Vector, occluders: &[Occluder], last_hit: &mut usize) -> bool {
    if let Some(occluder) = occluders.get(*last_hit) {
        if distance_squared(center, occluder.center) < occluder.radius_sq {
            return true;
        }
    }
    for (i, occluder) in occluders.iter().enumerate() {
        if distance_squared(center, occluder.center) < occluder.radius_sq {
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

/// Add points with the distance `point_radius` to the center of a sphere to the surface,
/// if a probe touching the sphere in direction of the respective point does not overlap
/// with any neighboring sphere.
///
/// Hence, the solvent accessible surface is obtained with the expanded sphere radius as
/// `point_radius` and the contact patch of the solvent excluded surface with the
/// sphere radius.
fn add_sphere_points(
    surface: &mut Surface,
    spheres: &SphereCollection,
    sphere: usize,
    point_radius: f32,
    sphere_points: &[Vector],
    neighbors: &[Occluder],
) {
    let center = spheres.centers[sphere];
    for point in spheres.accessible_points(sphere, sphere_points, neighbors) {
        surface.push(
            add(center, scale(point, point_radius)),
            point,
            sphere as i64,
        );
    }
}

/// Add the points on the saddle-shaped surface patch between two spheres.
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

/// Find the two positions, where the center of a probe touches three spheres
/// simultaneously, i.e. the intersections of the three expanded spheres.
///
/// Returns `None`, if there are no such positions.
fn probe_centers(centers: [Vector; 3], expanded_radii: [f32; 3]) -> Option<[Vector; 2]> {
    // Set up a coordinate system, where the first sphere is in the origin,
    // the second sphere is on the x-axis and the third sphere is in the xy-plane
    let difference_j = sub(centers[1], centers[0]);
    let difference_k = sub(centers[2], centers[0]);
    let x_j = norm(difference_j);
    if x_j == 0.0 {
        return None;
    }
    let x_axis = scale(difference_j, 1.0 / x_j);
    let x_k = dot(x_axis, difference_k);
    let in_plane = sub(difference_k, scale(x_axis, x_k));
    let y_k = norm(in_plane);
    if y_k < f32::EPSILON * x_j {
        // The spheres are collinear
        return None;
    }
    let y_axis = scale(in_plane, 1.0 / y_k);
    let z_axis = cross(x_axis, y_axis);

    let [radius_i_sq, radius_j_sq, radius_k_sq] = expanded_radii.map(|radius| radius.powi(2));
    let x = (radius_i_sq - radius_j_sq + x_j.powi(2)) / (2.0 * x_j);
    let y = (radius_i_sq - radius_k_sq + x_k.powi(2) + y_k.powi(2)) / (2.0 * y_k) - x * x_k / y_k;
    let z_sq = radius_i_sq - x.powi(2) - y.powi(2);
    if z_sq <= 0.0 {
        // The three expanded spheres have no common intersection
        return None;
    }
    let z = z_sq.sqrt();

    let base = add(centers[0], add(scale(x_axis, x), scale(y_axis, y)));
    Some([add(base, scale(z_axis, z)), sub(base, scale(z_axis, z))])
}

/// Add the points on the concave surface patches, where the given probes face the
/// spheres they touch.
///
/// The patch of a probe is the spherical triangle between its three contact points.
/// However, a probe that touches more than three spheres is represented by a group of
/// probes at the same position, one for each triplet of spheres, whose triangles
/// overlap.
/// Hence, the probes of a group share a single patch:
/// It comprises the points that lie in any of the triangles and thus covers the
/// spherical polygon between all contact points exactly once.
///
/// Returns the group of the probe each added point originates from.
fn add_concave_points(
    surface: &mut Surface,
    probes: &[FixedProbe],
    groups: &[usize],
    probe_radius: f32,
    sphere_points: &[Vector],
) -> Vec<usize> {
    // Bring the probes of each group together
    let mut order: Vec<usize> = (0..probes.len()).collect();
    order.sort_by_key(|probe| groups[*probe]);

    let mut point_groups: Vec<usize> = Vec::new();
    // The probe center and the planes enclosing the triangle
    let mut triangles: Vec<(Vector, [Vector; 3])> = Vec::new();
    for group in order.chunk_by(|probe_i, probe_j| groups[*probe_i] == groups[*probe_j]) {
        triangles.clear();
        triangles.extend(
            group
                .iter()
                .map(|probe| (probes[*probe].center, probes[*probe].triangle_planes())),
        );
        for point in sphere_points {
            // If multiple triangles contain the point, only the first one is used
            let Some((center, _)) = triangles
                .iter()
                .find(|(_, planes)| planes.iter().all(|plane| dot(*plane, *point) > 0.0))
            else {
                continue;
            };
            surface.push(
                add(*center, scale(*point, probe_radius)),
                scale(*point, -1.0),
                REENTRANT_INDEX,
            );
            point_groups.push(groups[group[0]]);
        }
    }
    point_groups
}

/// Find the probes, whose centers are at approximately the same position.
///
/// Returns the group for each probe, given as the index of the first probe in the
/// group.
fn group_coincident_probes(
    py: Python<'_>,
    probes: &[Vector],
    cell_list: &CellList,
) -> PyResult<Vec<usize>> {
    // Follow the links to the first probe of a group
    fn first_probe(groups: &[usize], mut probe: usize) -> usize {
        while groups[probe] != probe {
            probe = groups[probe];
        }
        probe
    }

    // Initially each probe is its own group
    let mut groups: Vec<usize> = (0..probes.len()).collect();
    for [probe_i, probe_j] in
        cell_list.get_atoms_from_slice(py, probes, &Radius::Single(PROBE_MERGE_DISTANCE))?
    {
        // Merge the groups of both probes by linking the later group to the earlier one
        let first_i = first_probe(&groups, probe_i);
        let first_j = first_probe(&groups, probe_j);
        groups[first_i.max(first_j)] = first_i.min(first_j);
    }
    Ok((0..probes.len())
        .map(|probe| first_probe(&groups, probe))
        .collect())
}

/// Remove points from a reentrant surface that lie inside another probe.
///
/// This happens where probes at adjacent positions overlap:
/// There the surface patches intersect each other and the parts beyond the intersection
/// are not part of the surface.
/// Only overlaps with the probes in the given cell list are considered, and only if
/// `is_other_probe` is true for the index of the point and the index of the probe.
fn remove_cusps(
    py: Python<'_>,
    surface: Surface,
    probes: &CellList,
    probe_radius: f32,
    is_other_probe: impl Fn(usize, usize) -> bool,
) -> PyResult<Surface> {
    let mut is_inside_probe = vec![false; surface.coord.len()];
    for [point, probe] in probes.get_atoms_from_slice(
        py,
        &surface.coord,
        &Radius::Single(probe_radius * (1.0 - CUSP_TOLERANCE)),
    )? {
        if is_other_probe(point, probe) {
            is_inside_probe[point] = true;
        }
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
