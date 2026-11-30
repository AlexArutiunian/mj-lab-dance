"""Deduplicate exactly matching file meshes without changing geoms or dynamics."""
from pathlib import Path


def deduplicate_meshes(spec):
    canonical={};aliases={};duplicates=[]
    for mesh in spec.meshes:
        if not mesh.file or not Path(mesh.file).is_absolute() or mesh.plugin.active:
            continue
        if any(len(getattr(mesh,name)) for name in ('uservert','userface','usernormal','usertexcoord','userfacenormal','userfacetexcoord')):
            continue
        key=(str(Path(mesh.file).resolve()),mesh.classname,mesh.content_type,
             tuple(mesh.scale),tuple(mesh.refpos),tuple(mesh.refquat),
             int(mesh.inertia),mesh.smoothnormal,mesh.maxhullvert,mesh.material,mesh.needsdf)
        if key in canonical:
            aliases[mesh.name]=canonical[key];duplicates.append(mesh)
        else:canonical[key]=mesh.name
    for geom in spec.geoms:
        if geom.meshname in aliases:geom.meshname=aliases[geom.meshname]
    for mesh in duplicates:spec.delete(mesh)
    return dict(removed_meshes=len(duplicates),remaining_meshes=len(spec.meshes))
