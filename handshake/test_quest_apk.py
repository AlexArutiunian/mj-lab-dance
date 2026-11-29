import json
from zipfile import ZipFile
import pytest
from .quest_apk import validate_dashboard_apk

@pytest.mark.parametrize('case',['valid','missing','empty','bad_atlas'])
def test_packaged_dashboard_font_gate(tmp_path,case):
    apk=tmp_path/'dashboard.apk'
    with ZipFile(apk,'w') as archive:
        if case!='missing':
            archive.writestr('res/raw/efigs.fnt',json.dumps({'Glyphs':[{}]* (100 if case!='empty' else 0)}))
            archive.writestr('res/raw/efigs_sdf.ktx',b'\xabKTX 11\xbb\r\n\x1a\n' if case!='bad_atlas' else b'wrong')
    if case=='valid':validate_dashboard_apk(apk)
    else:
        with pytest.raises(ValueError,match='font'):validate_dashboard_apk(apk)
