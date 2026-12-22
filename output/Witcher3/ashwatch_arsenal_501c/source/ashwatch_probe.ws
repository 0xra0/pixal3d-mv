exec function ashwatchresourcetest()
{
    var mesh : CMesh;
    if (LoadResource("gameplay\templates\signs\pc_igni_proj_cone.w2ent", true))
        LogChannel('Ashwatch501c', "vanilla entity loaded");
    else
        LogChannel('Ashwatch501c', "vanilla entity FAILED");

    mesh = (CMesh)LoadResource("items\ashwatch_501c\ashwatch_cuirass.w2mesh", true);
    if (mesh)
        LogChannel('Ashwatch501c', "cuirass mesh loaded; material slots " + mesh.materials.Size());
    else
        LogChannel('Ashwatch501c', "cuirass mesh FAILED");

    mesh = (CMesh)LoadResource("items\ashwatch_501c\ashwatch_sword.w2mesh", true);
    if (mesh)
        LogChannel('Ashwatch501c', "sword mesh loaded; material slots " + mesh.materials.Size());
    else
        LogChannel('Ashwatch501c', "sword mesh FAILED");

    if (LoadResource("items\ashwatch_501c\ashwatch_cuirass_mat000_d01.xbm", true))
        LogChannel('Ashwatch501c', "cuirass diffuse loaded");
    else
        LogChannel('Ashwatch501c', "cuirass diffuse FAILED");
    if (LoadResource("items\ashwatch_501c\ashwatch_cuirass_mat000_n01.xbm", true))
        LogChannel('Ashwatch501c', "cuirass normals loaded");
    else
        LogChannel('Ashwatch501c', "cuirass normals FAILED");
    if (LoadResource("items\ashwatch_501c\ashwatch_sword_mat000_d01.xbm", true))
        LogChannel('Ashwatch501c', "sword diffuse loaded");
    else
        LogChannel('Ashwatch501c', "sword diffuse FAILED");
    if (LoadResource("items\ashwatch_501c\ashwatch_sword_mat000_n01.xbm", true))
        LogChannel('Ashwatch501c', "sword normals loaded");
    else
        LogChannel('Ashwatch501c', "sword normals FAILED");
    LogChannel('Ashwatch501c', "ASHWATCH_RESOURCE_PROBE_DONE");
}
