"""Reject dashboard APKs without the bundled font required by TinyUI."""
import json
from zipfile import ZipFile,BadZipFile

def validate_dashboard_apk(path):
    try:
        with ZipFile(path) as archive:
            font=json.loads(archive.read('res/raw/efigs.fnt'))
            atlas=archive.read('res/raw/efigs_sdf.ktx')
        if len(font.get('Glyphs',[]))<64:raise ValueError('font has no usable glyph table')
        if not atlas.startswith(b'\xabKTX 11\xbb\r\n\x1a\n'):raise ValueError('invalid font atlas')
    except (OSError,KeyError,ValueError,BadZipFile) as error:
        raise ValueError(f'APK dashboard font is missing or invalid: {path}. Rebuild with prepareG1FontResources.') from error
