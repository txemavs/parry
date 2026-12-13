use parry3d::math::{Pose, Rotation, Vector};
use parry3d::query::{contact, intersection_test};
use parry3d::shape::{Capsule, Cuboid, Shape};

#[test]
#[allow(clippy::excessive_precision)] // Preserve the original repro inputs.
fn shallow_capsule_cuboid_contact() {
    let capsule = Capsule::new_y(0.011754128470797015, 0.008);
    let capsule_pose = Pose::from_parts(
        Vector::new(
            -0.01296553460165573,
            1.188180333993669,
            -0.32648843866415256,
        ),
        Rotation::from_xyzw(
            -0.6837099164229433,
            0.012729152526242994,
            0.21552114764969027,
            -0.697086304355668,
        ),
    );
    let cuboid = Cuboid::new(Vector::new(
        0.0020000000949949026,
        0.010999999940395355,
        0.05999999865889549,
    ));
    let cuboid_pose = Pose::from_parts(
        Vector::new(
            0.0005545200547203422,
            1.2012732028961182,
            -0.324682354927063,
        ),
        Rotation::from_xyzw(
            0.017311954870820045,
            0.0008861828246153891,
            -0.024919960647821426,
            0.9995391964912415,
        ),
    );

    let capsule: &dyn Shape = &capsule;
    let cuboid: &dyn Shape = &cuboid;
    for (pos1, shape1, pos2, shape2) in [
        (&capsule_pose, capsule, &cuboid_pose, cuboid),
        (&cuboid_pose, cuboid, &capsule_pose, capsule),
    ] {
        assert!(
            intersection_test(pos1, shape1, pos2, shape2)
                .unwrap()
                .intersecting
        );
        for prediction in [0.0, 0.05] {
            let contact = contact(pos1, shape1, pos2, shape2, prediction)
                .unwrap()
                .expect("overlapping capsule and cuboid must report a contact");
            // The analytic depth is about 34.9 µm. Allow EPA's f32 convergence tolerance.
            let expected_dist = -3.49e-5;
            assert!(
                (contact.dist - expected_dist).abs() < 100.0 * f32::EPSILON,
                "unexpected contact: {contact:?}",
            );
        }
    }
}
