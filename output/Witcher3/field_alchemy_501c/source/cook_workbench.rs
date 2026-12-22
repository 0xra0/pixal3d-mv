use std::{
    collections::BTreeSet,
    env,
    error::Error,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};
use w3modworkbench::{
    bundle::Bundle,
    bundle_packer::pack_workspace,
    cr2w::batch::ProtectedFolders,
    meshes::MeshFile,
    projects::{WorkbenchProject, mesh_edit},
    texture_cache::TextureCache,
};

fn main() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env::args_os().nth(1).ok_or("Pass the asset pack directory")?);
    let project_dir = root.join("workbench_project");
    let protected = ProtectedFolders {
        game: Some("/mnt/ssd/Games/The Witcher 3 Wild Hunt Remastered".into()),
        redkits: vec!["/mnt/sata/Games/The Witcher 3 REDkit".into()],
    };
    let project = WorkbenchProject::create_protected(
        &project_dir, "Field Alchemy 501c", "scripts", &protected,
    )?;
    let folder = r"environment\decorations\field_alchemy_501c";
    let mut expected = BTreeSet::new();
    for name in ["field_chest", "copper_alembic", "remedy_jar"] {
        let glb = root.join("workbench").join(format!("{name}.glb"));
        let target = format!(r"{folder}\{name}.w2mesh");
        let draft = Arc::new(mesh_edit::create(&glb, &target, |_| None)?);
        for line in &draft.lines { println!("{name}: {line}"); }
        for line in &draft.warnings { println!("{name} warning: {line}"); }
        assert_eq!(draft.mesh().chunks.len(), 2, "{name}: expected both LODs");
        assert_eq!(draft.pictures().len(), 4, "{name}: expected diffuse and normal per LOD");
        let plan = mesh_edit::prepare(&project.file_path, &target, draft.clone(), &protected)?;
        assert_eq!(plan.conflicts().count(), 0);
        let saved = mesh_edit::save(&plan, false, &protected, &[])?;
        let reopened = MeshFile::open_loose(&saved)?;
        assert_eq!(reopened.chunks, draft.mesh().chunks);
        expected.insert(target.clone());
        expected.insert(format!("{target}.1.buffer"));
        for pic in draft.pictures() {
            expected.insert(pic.texture_path().to_owned());
        }
        println!("{name}: saved and reopened {}", saved.display());
    }
    let output = project.build_path();
    let packed = pack_workspace(&project.workspace_path(), &output, &AtomicBool::new(false), |_| {})?;
    assert!(packed.has_texture_cache);
    let mut entries = BTreeSet::new();
    for artifact in &packed.bundles {
        let bundle = Bundle::open(output.join(&artifact.name))?;
        for entry in &bundle.entries {
            entries.insert(entry.path.to_ascii_lowercase());
        }
    }
    for path in &expected {
        assert!(entries.contains(path), "Missing packaged resource: {path}");
    }
    let cache = TextureCache::open(output.join("texture.cache"))?;
    assert_eq!(cache.entries.len(), 12);
    println!("Verified {} bundled resources and {} cooked textures", expected.len(), cache.entries.len());
    println!("Project {}", project.file_path.display());
    println!("Build {}", output.display());
    Ok(())
}
