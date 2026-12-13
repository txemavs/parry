use parry3d::math::{Pose, Rotation, Vector};
use parry3d::query::{contact, intersection_test, Contact};
use parry3d::shape::{Ball, Capsule, ConvexPolyhedron, Cuboid, Segment, Shape};

const GAPS_MM: [f32; 14] = [
    -1.0, -0.5, -0.25, -0.1, -0.05, -0.035, -0.02, -0.01, 0.01, 0.035, 0.1, 1.0, 5.0, 10.0,
];
const PREDICTION: f32 = 0.05;
const DISTANCE_TOL: f32 = 0.015e-3;

struct Rng(u64);

impl Rng {
    fn range(&mut self, min: f32, max: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let unit = (self.0 >> 40) as f32 / (1 << 24) as f32;
        min + unit * (max - min)
    }

    fn rotation(&mut self) -> Rotation {
        use std::f32::consts::PI;
        Rotation::from_rotation_x(self.range(-PI, PI))
            * Rotation::from_rotation_y(self.range(-PI, PI))
            * Rotation::from_rotation_z(self.range(-PI, PI))
    }
}

#[derive(Default, Debug)]
struct Stats {
    queries: usize,
    missing: usize,
    wrong_sign: usize,
    wrong_intersection: usize,
    wrong_zero_prediction: usize,
    inaccurate: usize,
    max_error_um: f32,
}

#[test]
fn shallow_contact_sweep() {
    let mut rng = Rng(0x5a17_2026_d3ca_f32a);

    for shape_name in ["capsule", "segment", "ball"] {
        for target_name in ["cuboid", "hull"] {
            let mut stats = Stats::default();
            for case in 0..512 {
                let half = Vector::new(
                    rng.range(0.0015, 0.012),
                    rng.range(0.010, 0.030),
                    rng.range(0.035, 0.085),
                );
                let cuboid = Cuboid::new(half);
                let mut vertices = Vec::new();
                for y_sign in [-1.0, 1.0] {
                    for z_sign in [-1.0, 1.0] {
                        vertices.push(Vector::new(half.x, y_sign * half.y, z_sign * half.z));
                        vertices.push(Vector::new(
                            -half.x,
                            y_sign * half.y * 0.8,
                            z_sign * half.z * 0.6,
                        ));
                    }
                }
                let hull = ConvexPolyhedron::from_convex_hull(&vertices).unwrap();
                let target: &dyn Shape = if target_name == "cuboid" {
                    &cuboid
                } else {
                    &hull
                };

                let radius = if shape_name == "segment" {
                    0.0
                } else {
                    rng.range(0.003, 0.012)
                };
                let length = if shape_name == "ball" {
                    0.0
                } else {
                    rng.range(0.002, 0.010)
                };
                let capsule = Capsule::new_y(length, radius);
                let segment = Segment::new(-Vector::Y * length, Vector::Y * length);
                let ball = Ball::new(radius);
                let shape: &dyn Shape = match shape_name {
                    "capsule" => &capsule,
                    "segment" => &segment,
                    "ball" => &ball,
                    _ => unreachable!(),
                };

                // Sample face, edge, and vertex normals for the rounded shapes. The
                // cuboid and tapered hull share the same +X face and its features.
                let feature = if shape_name == "segment" { 0 } else { case % 3 };
                let mut witness = Vector::new(
                    half.x,
                    rng.range(-0.15, 0.15) * half.y,
                    rng.range(-0.15, 0.15) * half.z,
                );
                let mut normal = Vector::X;
                if feature >= 1 {
                    witness.y = half.y;
                    normal.y = rng.range(0.25, 2.0);
                }
                if feature == 2 {
                    witness.z = half.z;
                    normal.z = rng.range(0.25, 2.0);
                }
                normal = normal.normalize();

                let shape_rotation = rng.rotation();
                let axis = shape_rotation * Vector::Y;
                // Place the nearer endpoint at a known signed distance from the
                // feature along its normal. The rounded shapes also offset by their radius.
                let endpoint_offset = if normal.dot(axis) > 0.0 {
                    axis * length
                } else {
                    -axis * length
                };
                let target_pose = Pose::from_parts(
                    Vector::new(
                        rng.range(-0.25, 0.25),
                        rng.range(-0.25, 0.25),
                        rng.range(-0.25, 0.25),
                    ),
                    rng.rotation(),
                );

                for gap_mm in GAPS_MM {
                    let gap = gap_mm * 1.0e-3;
                    let shape_pose = target_pose
                        * Pose::from_parts(
                            witness + normal * (radius + gap) + endpoint_offset,
                            shape_rotation,
                        );

                    for (order, (p1, s1, p2, s2)) in [
                        (&shape_pose, shape, &target_pose, target),
                        (&target_pose, target, &shape_pose, shape),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        stats.queries += 1;
                        let case_description = || {
                            format!("{shape_name}/{target_name} case={case} gap={gap_mm} mm order={order}")
                        };
                        let penetrating = gap < 0.0;
                        // Record the existing GJK boundary ambiguities at smaller gaps.
                        // Require agreement on both sides once outside that band.
                        let away_from_boundary = gap_mm.abs() >= 0.25;

                        let hit = intersection_test(p1, s1, p2, s2).unwrap().intersecting;
                        stats.wrong_intersection += usize::from(hit != penetrating);
                        if penetrating || away_from_boundary {
                            assert_eq!(hit, penetrating, "intersection: {}", case_description());
                        }

                        let zero_prediction = contact(p1, s1, p2, s2, 0.0).unwrap().is_some();
                        stats.wrong_zero_prediction += usize::from(zero_prediction != penetrating);
                        if penetrating || away_from_boundary {
                            assert_eq!(
                                zero_prediction,
                                penetrating,
                                "zero prediction: {}",
                                case_description()
                            );
                        }

                        let Some(Contact {
                            dist,
                            point1,
                            point2,
                            normal1,
                            normal2,
                            ..
                        }) = contact(p1, s1, p2, s2, PREDICTION).unwrap()
                        else {
                            stats.missing += 1;
                            assert!(
                                !penetrating && !away_from_boundary,
                                "missing contact: {}",
                                case_description()
                            );
                            continue;
                        };

                        let wrong_sign = (dist < 0.0) != penetrating;
                        stats.wrong_sign += usize::from(wrong_sign);
                        let error = (dist - gap).abs();
                        stats.inaccurate += usize::from(error > DISTANCE_TOL);
                        stats.max_error_um = stats.max_error_um.max(error * 1.0e6);
                        if away_from_boundary {
                            assert!(
                                !wrong_sign && error <= DISTANCE_TOL,
                                "distance {dist} m: {}",
                                case_description(),
                            );
                        }

                        assert!(
                            dist.is_finite()
                                && point1.is_finite()
                                && point2.is_finite()
                                && (normal1.length_squared() - 1.0).abs() < 1.0e-4
                                && (normal2 + normal1).length_squared() < 1.0e-8
                                && ((point2 - point1).dot(normal1) - dist).abs() < 1.0e-6,
                            "invalid witnesses: {}",
                            case_description(),
                        );
                    }
                }
            }
            println!("{shape_name}/{target_name} {stats:?}");
        }
    }
}
