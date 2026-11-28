"""Export the saved draw.io diagrams to vector PDFs used by the manuscripts.

The existing draw.io files are the source of truth, including manual edits.
Rendering uses pinned mxGraph 4.2.2 in a separate local headless Chrome profile.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import xml.etree.ElementTree as ET

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CodexFigureTools/mxgraph-4.2.2"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
@page {size:__WIDTH__mm __HEIGHT__mm;margin:0}
html,body{margin:0;padding:0;width:__WIDTH__mm;height:__HEIGHT__mm}
#graph{position:relative;width:__WIDTH__mm;height:__HEIGHT__mm;overflow:hidden}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}
</style><script>var module={exports:{}};</script><script src="__LIBRARY__"></script>
</head><body><div id="graph"></div><script>
window.onerror=function(message){document.documentElement.dataset.error=message;};
try {
  const mx=module.exports({mxLoadResources:false,mxLoadStylesheets:false,mxBasePath:'.'});
  Object.assign(window,mx);
  const graph=new mx.mxGraph(document.getElementById('graph'));
  graph.setHtmlLabels(true); graph.setEnabled(false);
  const image=graph.getImage;
  graph.getImage=function(state){
    const value=image.call(this,state);
    return value&&value.startsWith('data:image/png,')?
      value.replace('data:image/png,','data:image/png;base64,'):value;
  };
  const documentXml=mx.mxUtils.parseXml(__MODEL__);
  const model=mx.mxUtils.parseXml(new XMLSerializer().serializeToString(
    documentXml.getElementsByTagName('mxGraphModel')[0]));
  new mx.mxCodec(model).decode(model.documentElement,graph.getModel());
  graph.refresh();
  document.fonts.ready.then(function(){
    const b=graph.getGraphBounds();
    const width=__WIDTH__*96/25.4, height=__HEIGHT__*96/25.4;
    const scale=Math.min(1,(width-4)/b.width,(height-4)/b.height);
    graph.view.setScale(scale);
    graph.view.setTranslate((width/scale-b.width)/2-b.x,(height/scale-b.height)/2-b.y);
    document.documentElement.dataset.rendered='true';
    document.documentElement.dataset.scale=String(scale);
  });
} catch(error) { document.documentElement.dataset.error=error.stack; }
</script></body></html>'''


def renderer_library():
    library = CACHE / "build.js"
    if library.exists():
        return library
    metadata = json.load(urllib.request.urlopen("https://registry.npmjs.org/mxgraph/4.2.2",timeout=30))
    payload = urllib.request.urlopen(metadata["dist"]["tarball"],timeout=45).read()
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(payload).digest()).decode()
    assert integrity == metadata["dist"]["integrity"]
    CACHE.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:gz") as archive:
        library.write_bytes(archive.extractfile("package/javascript/dist/build.js").read())
    (CACHE/"source.json").write_text(json.dumps(metadata["dist"],indent=2),encoding="utf-8")
    return library


def export(source, target, library, temporary):
    payload = source.read_bytes()
    xml = payload.decode("utf-8-sig")
    model = ET.fromstring(xml).find(".//mxGraphModel")
    width = float(model.get("pageWidth"))*25.4/96
    height = float(model.get("pageHeight"))*25.4/96
    replacements = dict(TITLE=source.stem,WIDTH=str(width),HEIGHT=str(height),
                        LIBRARY=html.escape(library.as_uri(),quote=True),MODEL=json.dumps(xml))
    page = PAGE
    for name,value in replacements.items():
        page = page.replace("__"+name+"__",value)
    html_path = temporary/(source.stem+".html")
    pdf_path = temporary/(source.stem+".pdf")
    html_path.write_text(page,encoding="utf-8")
    command = [str(CHROME),"--headless=new","--disable-gpu","--no-first-run",
               "--no-default-browser-check","--allow-file-access-from-files",
               "--no-pdf-header-footer","--virtual-time-budget=4000",
               "--user-data-dir="+str(temporary/"browser-profile"),
               "--print-to-pdf="+str(pdf_path),"--dump-dom",html_path.as_uri()]
    result = subprocess.run(command,capture_output=True,timeout=50)
    dom = result.stdout.decode("utf-8",errors="replace")
    error = re.search(r'data-error="([^"]*)"',dom)
    if result.returncode or error or 'data-rendered="true"' not in dom:
        raise RuntimeError(html.unescape(error[1]) if error else result.stderr.decode(errors="replace"))
    document = PdfReader(pdf_path)
    assert len(document.pages)==1 and len(document.pages[0].extract_text())>60
    assert source.read_bytes()==payload,"The diagram changed while being exported"
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(pdf_path,target)
    return dict(source=str(source.relative_to(ROOT)),target=str(target.relative_to(ROOT)),
                source_sha256=hashlib.sha256(payload).hexdigest(),
                pdf_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                width_mm=width,height_mm=height,
                scale=float(re.search(r'data-scale="([^"]+)"',dom)[1]))


def main():
    library = renderer_library()
    records = []
    with tempfile.TemporaryDirectory(prefix="drawio-paper-") as folder:
        temporary = Path(folder)
        for language in ("en","zh"):
            destination = ROOT/"manuscript"/("chinese/figures" if language=="zh" else "figures")
            for name in ("architecture_overview","refiner_detail"):
                source = ROOT/"results/network_architecture"/f"{name}_{language}.drawio"
                target = destination/(source.stem+".pdf")
                records.append(export(source,target,library,temporary))
                print("EXPORTED",target.relative_to(ROOT),flush=True)
    receipt = dict(renderer="mxGraph 4.2.2 + local headless Chrome",figures=records)
    (ROOT/"manuscript/figures/architecture_exports.json").write_text(
        json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
