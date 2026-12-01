"""Install the official pinned Linux scrcpy audio client into the user cache."""
import hashlib,os,tarfile,tempfile
from pathlib import Path
from urllib.request import urlopen

VERSION='5.0.1'
SHA256='9f969d30cc574816077edecda65719c1c70b0aee1df1ba5fa00779ac07b8fd6e'
ROOT=Path.home()/'.cache/g1-stream/scrcpy'
ARCHIVE='scrcpy-linux-x86_64-v'+VERSION+'.tar.gz'
URL='https://github.com/Genymobile/scrcpy/releases/download/v'+VERSION+'/'+ARCHIVE


def main():
    ROOT.mkdir(parents=True,exist_ok=True);archive=ROOT/ARCHIVE
    if not archive.exists():
        temporary=archive.with_suffix('.part');size=0
        with urlopen(URL,timeout=30) as response,temporary.open('wb') as output:
            while True:
                chunk=response.read(1024*1024)
                if not chunk:break
                size+=len(chunk)
                if size>25*1024*1024:raise ValueError('Unexpected archive size')
                output.write(chunk)
        temporary.replace(archive)
    with archive.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=SHA256:raise ValueError('scrcpy archive checksum mismatch')
    with tarfile.open(archive) as source:
        for entry in source.getmembers():
            entry=tarfile.data_filter(entry,str(ROOT))
            destination=ROOT/entry.name
            if entry.isdir():destination.mkdir(parents=True,exist_ok=True);continue
            if not entry.isfile():raise ValueError('Unexpected archive member')
            data=source.extractfile(entry).read()
            if destination.exists() and hashlib.sha256(destination.read_bytes()).digest()==hashlib.sha256(data).digest():continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=destination.parent,delete=False) as target:
                target.write(data);temporary=Path(target.name)
            temporary.chmod(entry.mode & 0o755)
            # Atomic replacement also works when an old executable is running.
            os.replace(temporary,destination)
    print('Verified official scrcpy '+VERSION+' in '+str(ROOT))


if __name__=='__main__':main()
