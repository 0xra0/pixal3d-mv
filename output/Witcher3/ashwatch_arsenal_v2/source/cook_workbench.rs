//! Cook both original equipment meshes and verify the native render buffers against the body rig.

use std::{
    collections::BTreeSet,
    env,
    error::Error,
    path::PathBuf,
    sync::atomic::AtomicBool,
};
use w3modworkbench::{
    animation::Skeleton,
    bundle::Bundle,
    bundle_packer::pack_workspace,
    cr2w::batch::ProtectedFolders,
    meshes::{MeshFile, math::{Mat4, Vec3}},
    projects::{WorkbenchProject, mesh_edit},
    texture_cache::TextureCache,
};

fn verify_skin(mesh: &MeshFile, rig: &Skeleton) {
    let mut reference = vec![Mat4::IDENTITY; rig.count()];
    rig.to_model(&rig.pose, &mut reference);
    let axis_points = [Vec3::ZERO, Vec3::new(1., 0., 0.), Vec3::new(0., 1., 0.), Vec3::new(0., 0., 1.)];
    let mut error = 0.0f32;
    for (name, inverse) in mesh.bone_names.iter().zip(&mesh.bone_inverse_binds) {
        let index = rig.names.iter().position(|candidate| candidate == name).unwrap();
        let neutral_pose = inverse.mul(&reference[index]);
        for point in axis_points {
            error = error.max((neutral_pose.transform_point(point) - point).length());
        }
    }
    assert!(error < 2e-5, "Wrong native inverse bind basis: {error}");
    let left = mesh.bone_names.iter().position(|bone| bone == "l_bicep").unwrap();
    let right = mesh.bone_names.iter().position(|bone| bone == "r_bicep").unwrap();
    let mut counts = [0usize; 2];
    for chunk in &mesh.chunks {
        assert!(chunk.skinned);
        let width = chunk.bones_per_vertex;
        for ((position, joint), weights) in chunk.positions.iter()
            .zip(chunk.bone_indices.chunks_exact(width))
            .zip(chunk.bone_weights.chunks_exact(width))
        {
            assert!((weights.iter().sum::<f32>() - 1.).abs() <= 1./255. + 1e-5);
            for (&joint, &weight) in joint.iter().zip(weights) {
                if weight == 0. {
                    continue;
                }
                if joint as usize == left {
                    assert!(position.x < 0.);
                    counts[0] += 1;
                } else if joint as usize == right {
                    assert!(position.x > 0.);
                    counts[1] += 1;
                }
            }
        }
    }
    assert!(counts.iter().all(|&count| count > 0));
    println!("Cuirass bind basis max error {error:.9}; correctly sided arm influences {counts:?}");
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let root = PathBuf::from(args.next().ok_or("Pass the output root")?);
    let bundle = Bundle::open(args.next().ok_or("Pass the bundle containing the base rig")?)?;
    let index = args.next().ok_or("Pass the rig's bundle index")?.into_string().unwrap().parse()?;
    let rig = Skeleton::read(&bundle.read_entry(index, 16 << 20)?)?;
    let project_dir = root.join("workbench_project");
    let protected = ProtectedFolders {
        game: Some("/mnt/ssd/Games/The Witcher 3 Wild Hunt Remastered".into()),
        redkits: vec!["/mnt/sata/Games/The Witcher 3 REDkit".into()],
    };
    let project = WorkbenchProject::create_protected(&project_dir, "Ashwatch Arsenal II 501c", "scripts", &protected)?;
    let mut expected = BTreeSet::new();
    for (name, skinned) in [("ashwatch_cuirass", true), ("ashwatch_sword", false)] {
        let glb = root.join(name).join(format!("{name}.glb"));
        let target = format!(r"items\ashwatch_v2_501c\{name}.w2mesh");
        let draft = mesh_edit::create(&glb, &target, |_| None)?;
        for line in draft.lines.iter().chain(&draft.warnings) {
            println!("{name}: {line}");
        }
        assert_eq!(draft.mesh().chunks.len(), 2);
        assert_eq!(draft.mesh().materials.len(), 1);
        assert_eq!(draft.pictures().len(), 2);
        let plan = mesh_edit::prepare(&project.file_path, &target, draft.into(), &protected)?;
        assert_eq!(plan.conflicts().count(), 0);
        let saved = mesh_edit::save(&plan, false, &protected, &[])?;
        let mesh = MeshFile::open_loose(&saved)?;
        assert_eq!(mesh.lod_distances.len(), 2);
        assert_eq!(mesh.chunks.len(), 2);
        assert!(mesh.chunks.iter().all(|chunk| chunk.skinned == skinned));
        if skinned {
            verify_skin(&mesh, &rig);
        }
        expected.insert(target.clone());
        expected.insert(format!("{target}.1.buffer"));
        expected.insert(format!(r"items\ashwatch_v2_501c\{name}_mat000_d01.xbm"));
        expected.insert(format!(r"items\ashwatch_v2_501c\{name}_mat000_n01.xbm"));
        println!("{name} native triangles by LOD: {:?}", mesh.chunks.iter().map(|chunk| chunk.indices.len()/3).collect::<Vec<_>>());
    }
    let output = project.build_path();
    let packed = pack_workspace(&project.workspace_path(), &output, &AtomicBool::new(false), |_| {})?;
    assert!(packed.has_texture_cache);
    let mut entries = BTreeSet::new();
    for artifact in &packed.bundles {
        let bundle = Bundle::open(output.join(&artifact.name))?;
        for (index, entry) in bundle.entries.iter().enumerate() {
            bundle.read_entry(index, 32 << 20)?;
            entries.insert(entry.path.to_ascii_lowercase());
        }
    }
    assert_eq!(entries, expected);
    let cache = TextureCache::open(output.join("texture.cache"))?;
    assert_eq!(cache.entries.len(), 4);
    println!("Verified {} bundled resources and {} streamed textures", entries.len(), cache.entries.len());
    println!("Project {}", project.file_path.display());
    Ok(())
}
