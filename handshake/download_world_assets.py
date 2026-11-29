"""Download one pinned MolmoSpaces house and its referenced THOR asset archives.

Run in a separate asset environment; no changes to the inference dependencies.
The resource server packs THOR objects by category, so dependencies are larger
than one house. Never downloads the complete MolmoSpaces dataset.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    from molmospaces_resources import ResourceManager,R2RemoteStorage
    from molmospaces_resources.behaviors import InstallMode
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.home()/'.cache/g1-world')
    parser.add_argument('--index',type=int,default=3)
    args=parser.parse_args();base=args.root.expanduser().absolute()
    logging.basicConfig(level=logging.INFO)
    versions={'scenes':{'procthor-10k-train':'20251122_with_occupancy'},'objects':{'thor':'20251117'}}
    manager=ResourceManager(R2RemoteStorage('mujoco-thor-resources'),versions,
        symlink_dir=base/'assets',cache_dir=base/'cache',
        source_overrides={('objects','thor'):{'install_mode':InstallMode.ON_DEMAND}})
    manager.setup()
    archives=manager.index_lookup('scenes','procthor-10k-train',str(args.index))
    if not archives:raise ValueError('Scene index not found')
    manager.install_packages('scenes',{'procthor-10k-train':archives})
    directory=base/'assets/scenes/procthor-10k-train'
    paths=[directory/f'train_{args.index}.xml',directory/f'train_{args.index}_ceiling.xml']
    dependencies=set()
    for path in paths:
        for element in ET.parse(path).getroot().iter():
            file=element.get('file','')
            if '/objects/thor/' in file:
                relative=Path(file.split('/objects/thor/',1)[1])
                dependencies.update(manager.find_archives('objects','thor',[relative]))
    print('Required object archives:',sorted(dependencies),flush=True)
    manager.install_packages('objects',{'thor':sorted(dependencies)})
    provenance=dict(project='https://github.com/allenai/molmospaces',code_tag='v0.2.9',
        dataset='https://huggingface.co/datasets/allenai/molmospaces',versions=versions,
        scenes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        object_archives=sorted(dependencies))
    (base/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Ready:',paths[-1])


if __name__=='__main__':main()
