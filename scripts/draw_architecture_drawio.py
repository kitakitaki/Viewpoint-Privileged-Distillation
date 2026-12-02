"""Build concise, editable draw.io architecture figures.

Only .drawio files are written to the figure directory. Optional QA previews go
to an explicitly supplied directory, outside the deliverables.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/network_architecture"
SOURCE = ROOT / "data/figure_sources/network_architecture/evidence"
MM = 1 / 25.4
PX_PER_MM = 96 / 25.4
BODY_PT = 9  # Chinese 小五号; 12 CSS pixels at 96 dpi.
TITLE_PT = BODY_PT
LATIN = "Times New Roman"
CHINESE = "SimSun"
SYMBOL = re.compile(r"C_M|T_D|S_D|S_R|q_i|r_i|s_i|a_i|D0")
CJK = re.compile(r"([\u2e80-\ua4cf\uf900-\ufaff\uff00-\uffef]+)")
COLORS = dict(text="#202d3c", line="#647488", frame="#d8e1e8", panel="#f7f9fb",
              frozen="#40799d", student="#2c8479", train="#be783f", loss="#816c9e",
              frozen_fill="#edf4f8", student_fill="#edf6f2", train_fill="#fbf2e9",
              loss_fill="#f3eff8")

LABELS = {
    "zh": {
        "inference":"(a) 推理", "training":"(b) 训练",
        "stages":["先验提取","实例输入","形状细化","深度合成"],
        "rgb":"RGB", "depth":"基础深度\nResNet-18 / DA-V2", "mask":"Mask R-CNN",
        "prior":"先验深度", "instances":"车辆掩码", "crop":"RGB + D0 + M",
        "sd":"学生 S_D", "sr":"适配 S_R", "fuse":"形状融合\n0.75 / 0.25",
        "paste":"残差回填", "distance":"距离修正 a_i（可选）", "output":"输出深度",
        "road":"车辆图块", "angle":"真值角 α", "teacher":"角度教师 Tα",
        "kd":"形状 / 关系蒸馏", "students":"学生 S_D / S_R", "real":"3DRealCar",
        "project":"RGB-D重投影", "only":"仅 S_R",
        "detail":"U形细化网络", "skip":"跳跃连接", "affinity":"亲和蒸馏",
        "view":"观测角头", "relative":"相对形状头", "aux":"S_R训练辅助头",
    },
    "en": {
        "inference":"(a) Inference", "training":"(b) Training",
        "stages":["Priors","Instances","Refinement","Composition"],
        "rgb":"RGB", "depth":"Depth prior\nResNet-18 / DA-V2", "mask":"Mask R-CNN",
        "prior":"Prior depth", "instances":"Car masks", "crop":"RGB + D0 + M",
        "sd":"Student S_D", "sr":"Adapted S_R", "fuse":"Shape fusion\n0.75 / 0.25",
        "paste":"Masked update", "distance":"Distance a_i (optional)", "output":"Output depth",
        "road":"Road crop", "angle":"GT angle α", "teacher":"Angle teacher Tα",
        "kd":"Shape / affinity KD", "students":"Students S_D / S_R", "real":"3DRealCar",
        "project":"RGB-D reprojection", "only":"S_R only",
        "detail":"U-shaped refiner", "skip":"Skip connections", "affinity":"Affinity KD",
        "view":"View head", "relative":"Relative-shape head", "aux":"S_R training heads",
    },
}





def text_runs(line):
    """Separate CJK, Latin and subscripts for both HTML and QA rendering."""
    result = []

    def ordinary(value):
        for part in CJK.split(value):
            if part:
                result.append((part, CHINESE if CJK.fullmatch(part) else LATIN, False))

    cursor = 0
    for match in SYMBOL.finditer(line):
        ordinary(line[cursor:match.start()])
        base,index = match[0].replace("D0","D_0").split("_")
        result.extend([(base,LATIN,False),(index,LATIN,True)])
        cursor = match.end()
    ordinary(line[cursor:])
    return result


def base_font(value):
    plain = html.unescape(re.sub(r"<[^>]+>", "", value))
    return CHINESE if CJK.search(plain) else LATIN


def label_html(value, size=BODY_PT, bold=False):
    lines = []
    for line in value.splitlines():
        parts = []
        for text,family,subscript in text_runs(line):
            text = html.escape(text)
            if subscript:
                text = f'<sub style="font-size:75%">{text}</sub>'
            parts.append(f'<span style="font-family:{family}">{text}</span>')
        lines.append("".join(parts))
    return (f'<div style="font-family:{base_font(value)};font-size:{size}pt;font-weight:{700 if bold else 400};'
            f'line-height:1.3;white-space:nowrap">'+"<br>".join(lines)+"</div>")


def assets():
    """Read the existing inference outputs; do not run any networks."""
    meta = json.loads((SOURCE/"inference.json").read_text(encoding="utf-8"))
    rgb = np.asarray(Image.open(ROOT/meta["image"]).convert("RGB"))
    prior = np.load(SOURCE/"prior_depth_m.npy")
    final = np.load(SOURCE/"final_depth_m.npy")
    masks = np.load(SOURCE/"native_vehicle_masks.npy")
    overlay = rgb.astype(float)
    colors = [(71,163,199),(219,149,82),(99,177,158),(157,128,193)]
    for index,mask in enumerate(masks):
        overlay[mask] = .48*overlay[mask]+.52*np.array(colors[index%4])
    with np.load(SOURCE/"vehicle_04.npz") as saved:
        sample = {key:saved[key] for key in saved.files}
    mask = sample["mask"]>0

    def heatmap(value, signed=False, masked=False):
        limit = float(np.max(np.abs(np.percentile(value[mask],[1,99])))) if signed else 80
        normalized = (value/limit+1)/2 if signed else value/limit
        rgba = plt.get_cmap("coolwarm" if signed else "magma")(np.clip(normalized,0,1))
        if masked:
            rgba[...,3] = mask
        return Image.fromarray(np.rint(rgba*255).astype("uint8"))

    return dict(rgb=Image.fromarray(rgb), prior=heatmap(prior), final=heatmap(final),
                instances=Image.fromarray(np.rint(overlay).astype("uint8")),
                crop=Image.fromarray(sample["rgb"]), mask=Image.fromarray(np.uint8(mask)*255),
                crop_prior=heatmap(sample["prior_depth_m"],masked=True),
                residual=heatmap(sample["student_shape_m"],signed=True,masked=True))


class Diagram:
    def __init__(self, language, height):
        self.language,self.height = language,height
        self.words = LABELS[language]
        self.nodes = {}
        self.count = 0
        self.box_checks = []
        self.fig = plt.figure(figsize=(180*MM,height*MM),dpi=180,facecolor="white")
        self.ax = self.fig.add_axes((0,0,1,1))
        self.ax.set(xlim=(0,180),ylim=(height,0))
        self.ax.axis("off")
        self.fig.canvas.draw()
        self.renderer = self.fig.canvas.get_renderer()
        self.xml = ET.Element("mxfile",host="app.diagrams.net")
        page = ET.SubElement(self.xml,"diagram",name="Architecture")
        graph = ET.SubElement(page,"mxGraphModel",grid="1",gridSize="5",page="1",pageScale="1",
                              pageWidth=str(180*PX_PER_MM),pageHeight=str(height*PX_PER_MM))
        self.root = ET.SubElement(graph,"root")
        ET.SubElement(self.root,"mxCell",id="0")
        ET.SubElement(self.root,"mxCell",id="1",parent="0")

    def cell(self, name, style, x,y,w,h, value=""):
        if not name:
            self.count += 1
            name = f"element{self.count}"
        cell = ET.SubElement(self.root,"mxCell",id=name,parent="1",vertex="1",style=style,value=value)
        ET.SubElement(cell,"mxGeometry",x=str(x*PX_PER_MM),y=str(y*PX_PER_MM),
                      width=str(w*PX_PER_MM),height=str(h*PX_PER_MM),attrib={"as":"geometry"})
        self.nodes[name] = (x,y,w,h)
        return name

    def draw_label(self,x,y,value,size=BODY_PT,bold=False,align="center"):
        line_gap = size*1.3*25.4/72
        line_widths = []
        for number,line in enumerate(value.splitlines()):
            runs = []
            for text,family,subscript in text_runs(line):
                font = font_manager.FontProperties(family=family,size=size*(.75 if subscript else 1),
                                                   weight=700 if bold else 400)
                width,_,_ = self.renderer.get_text_width_height_descent(text,font,ismath=False)
                runs.append((text,font,width/self.fig.dpi*25.4,subscript,family))
            width = sum(run[2] for run in runs)
            line_widths.append(width)
            left = x-width/2 if align=="center" else x
            baseline = y+(number-(len(value.splitlines())-1)/2)*line_gap+size*25.4/72*.28
            for text,font,run_width,subscript,family in runs:
                artist = self.ax.text(left,baseline+(size*25.4/72*.16 if subscript else 0),text,
                                      fontproperties=font,ha="left",va="baseline",color=COLORS["text"],zorder=8)
                if bold and family==CHINESE:
                    artist.set_path_effects([patheffects.withStroke(linewidth=.12,foreground=COLORS["text"])])
                left += run_width
        return max(line_widths),len(value.splitlines())*line_gap

    def text(self,x,y,key,bold=False,align="center",size=BODY_PT,background=False):
        value = self.words.get(key,key)
        w,h = self.draw_label(x,y,value,size,bold,align)
        left = x-w/2 if align=="center" else x
        fill = "#ffffff" if background else "none"
        style = (f'text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;spacing=0;'
                 f'fontFamily={base_font(value)};fontSize={size*4/3};fontStyle={int(bold)};'
                 f'fontColor={COLORS["text"]};strokeColor=none;fillColor={fill};')
        self.cell(None,style,left-.4,y-h/2,w+.8,h,label_html(value,size,bold))

    def rect(self,x,y,w,h,family="frame",fill="panel",name=None):
        color = COLORS.get(family,family)
        face = COLORS.get(fill,fill)
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.8",
                          facecolor=face,edgecolor=color,linewidth=.55,zorder=0))
        return self.cell(name,f'rounded=1;arcSize=6;fillColor={face};strokeColor={color};',x,y,w,h)

    def box(self,name,x,y,w,h,key,family="frozen"):
        value = self.words.get(key,key)
        color,fill = COLORS[family],COLORS[family+"_fill"]
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.8",
                          facecolor=fill,edgecolor=color,linewidth=.85,zorder=2))
        tw,th = self.draw_label(x+w/2,y+h/2,value)
        self.box_checks.append(dict(name=name,text_width_mm=tw,box_width_mm=w,text_height_mm=th,box_height_mm=h))
        style = (f'rounded=1;arcSize=6;html=1;whiteSpace=wrap;spacing=0;'
                 f'fillColor={fill};strokeColor={color};strokeWidth=1.1;'
                 f'fontFamily={base_font(value)};fontSize=12;fontColor={COLORS["text"]};')
        return self.cell(name,style,x,y,w,h,label_html(value))

    def image(self,name,image,x,y,w,h):
        self.ax.imshow(image.convert("RGBA"),extent=(x,x+w,y+h,y),aspect="auto",interpolation="none",zorder=2)
        buffer = io.BytesIO()
        image.save(buffer,format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        style = f'shape=image;imageAspect=0;image=data:image/png,{encoded};'
        return self.cell(name,style,x,y,w,h)

    def arrow(self,points,family="line",dashed=False,source=None,target=None,exit=(1,.5),entry=(0,.5)):
        color = COLORS[family]
        self.ax.plot(*zip(*points),color=color,linewidth=.7,linestyle=(0,(3,2)) if dashed else "-",zorder=3)
        self.ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle="-|>",mutation_scale=6,
                          color=color,linewidth=.7,shrinkA=0,shrinkB=0,zorder=4))
        self.count += 1
        attrs = dict(id=f"edge{self.count}",parent="1",edge="1")
        if source: attrs["source"] = source
        if target: attrs["target"] = target
        style = (f'endArrow=block;strokeColor={color};dashed={int(dashed)};rounded=0;'
                 f'exitX={exit[0]};exitY={exit[1]};entryX={entry[0]};entryY={entry[1]};'
                 'exitPerimeter=0;entryPerimeter=0;')
        cell = ET.SubElement(self.root,"mxCell",**attrs,style=style)
        geo = ET.SubElement(cell,"mxGeometry",relative="1",attrib={"as":"geometry"})
        for point,name in [(points[0],"sourcePoint"),(points[-1],"targetPoint")]:
            ET.SubElement(geo,"mxPoint",x=str(point[0]*PX_PER_MM),y=str(point[1]*PX_PER_MM),attrib={"as":name})
        waypoints = ET.SubElement(geo,"Array",attrib={"as":"points"})
        for x,y in points[1:-1]:
            ET.SubElement(waypoints,"mxPoint",x=str(x*PX_PER_MM),y=str(y*PX_PER_MM))

    def feature(self,name,x,y,h):
        for index,shift in enumerate((1,.5,0)):
            self.ax.add_patch(Rectangle((x+shift,y-shift),6,h,facecolor=COLORS["student_fill"],
                              edgecolor=COLORS["student"],linewidth=.6,zorder=2))
            self.cell(name if index==2 else None,
                      f'fillColor={COLORS["student_fill"]};strokeColor={COLORS["student"]};',x+shift,y-shift,6,h)

    def highlight(self,x,y,w,h):
        self.ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=COLORS["loss"],linestyle="--",linewidth=.8,zorder=3))
        self.cell(None,f'fillColor=none;strokeColor={COLORS["loss"]};dashed=1;',x,y,w,h)


    def save(self,name,preview_dir=None):
        for check in self.box_checks:
            assert check["text_width_mm"]<=check["box_width_mm"]-1,check
            assert check["text_height_mm"]<=check["box_height_mm"]-1,check
        path = OUT/f"{name}_{self.language}.drawio"
        ET.ElementTree(self.xml).write(path,encoding="utf-8",xml_declaration=True)
        if preview_dir:
            preview_dir.mkdir(parents=True,exist_ok=True)
            self.fig.savefig(preview_dir/f"{path.stem}.png",dpi=220,facecolor="white")
        plt.close(self.fig)
        return path


def overview(language,images):
    d = Diagram(language,120)
    d.text(3,4.5,"inference",bold=True,align="left",size=TITLE_PT)
    for x,w,index in [(2,59,0),(63,29,1),(94,52,2),(148,31,3)]:
        d.rect(x,10,w,67)
        d.text(x+w/2,14,d.words["stages"][index],bold=True)
    d.image("rgb",images["rgb"],5,29,19,19*375/1242)
    d.text(14.5,40,"rgb")
    d.box("depth",30,23,28,12,"depth")
    d.box("segment",30,41,28,11,"mask")
    d.arrow([(24,31.9),(26.5,31.9),(26.5,29),(30,29)],source="rgb",target="depth")
    d.arrow([(24,31.9),(26.5,31.9),(26.5,46.5),(30,46.5)],source="rgb",target="segment")
    d.image("prior_example",images["prior"],5,60,25,25*375/1242)
    d.text(17.5,72,"prior")
    d.image("mask_example",images["instances"],33,60,25,25*375/1242)
    d.text(45.5,72,"instances")
    for name,x,y in [("mask",71,26),("crop_prior",69,28),("crop",67,30)]:
        d.image(name,images[name],x,y,17,17)
    d.text(77,54,"crop")
    d.arrow([(58,29),(61.5,29),(61.5,34),(67,34)],"frozen",source="depth",target="crop",entry=(0,4/17))
    d.arrow([(58,46.5),(61.5,46.5),(61.5,43),(67,43)],"frozen",source="segment",target="crop",entry=(0,13/17))
    d.arrow([(24,31.9),(26.5,31.9),(26.5,56),(64,56),(64,49),(70,49),(70,47)],"frozen",source="rgb",target="crop",entry=(3/17,1))
    d.box("studentD",96,25,23,12,"sd","student")
    d.box("studentR",96,43,23,12,"sr","student")
    d.arrow([(84,38.5),(91,38.5),(91,31),(96,31)],"student",source="crop",target="studentD")
    d.arrow([(84,38.5),(91,38.5),(91,49),(96,49)],"student",source="crop",target="studentR")
    d.box("fusion",125,32,21,14,"fuse","student")
    d.arrow([(119,31),(122,31),(122,36),(125,36)],"student",source="studentD",target="fusion",entry=(0,4/14))
    d.arrow([(119,49),(122,49),(122,42),(125,42)],"student",source="studentR",target="fusion",entry=(0,10/14))
    d.box("compose",151,32,26,14,"paste")
    d.arrow([(146,39),(151,39)],"student",source="fusion",target="compose")
    d.arrow([(44,23),(44,18),(174,18),(174,28),(164,28),(164,32)],"frozen",source="depth",target="compose",exit=(.5,0),entry=(.5,0))
    d.text(116,18,"D0",background=True)
    d.arrow([(58,46.5),(61.5,46.5),(61.5,75),(178.5,75),(178.5,43),(177,43)],"frozen",source="segment",target="compose",entry=(1,11/14))
    d.text(156,75,"M",background=True)
    d.box("distance",96,61,50,10,"distance","loss")
    d.arrow([(84,44),(90.5,44),(90.5,66),(96,66)],"loss",True,source="crop",target="distance",exit=(1,14/17))
    d.arrow([(146,66),(148.5,66),(148.5,43),(151,43)],"loss",True,source="distance",target="compose",entry=(0,11/14))
    d.image("final",images["final"],151,56,26,26*375/1242)
    d.arrow([(164,46),(164,56)],"student",source="compose",target="final",exit=(.5,1),entry=(.5,0))
    d.text(164,69,"output")

    d.rect(2,81,176,37)
    d.text(4,85,"training",bold=True,align="left",size=TITLE_PT)
    d.box("road",5,93,25,10,"road")
    d.box("angle",5,106,25,8,"angle","train")
    d.box("teacher",39,93,26,10,"teacher","train")
    d.box("kd",77,93,36,10,"kd","loss")
    d.box("students",127,93,46,10,"students","student")
    d.arrow([(30,98),(39,98)],"frozen",source="road",target="teacher")
    d.arrow([(30,110),(34,110),(34,101),(39,101)],"train",source="angle",target="teacher",entry=(0,.8))
    d.arrow([(65,98),(77,98)],"train",source="teacher",target="kd")
    d.arrow([(113,95.5),(127,95.5)],"loss",True,source="kd",target="students",exit=(1,.25),entry=(0,.25))
    d.arrow([(127,100.5),(113,100.5)],"student",source="students",target="kd",exit=(0,.75),entry=(1,.75))
    d.arrow([(17.5,93),(17.5,90),(150,90),(150,93)],"frozen",source="road",target="students",exit=(.5,0),entry=(.5,0))
    d.box("real",39,107,26,8,"real","train")
    d.box("project",77,107,36,8,"project","train")
    d.arrow([(65,111),(77,111)],"train",source="real",target="project")
    d.arrow([(113,111),(119,111),(119,105.5),(160,105.5),(160,103)],"loss",True,source="project",target="students",entry=(33/46,1))
    d.text(145,110,"only")
    return d


def detail(language,images):
    d = Diagram(language,81)
    d.text(4,5,"detail",bold=True,align="left",size=TITLE_PT)
    d.text(148,5,"3 × 3 Conv × 2 + ReLU")
    d.text(86,11,"skip")
    for key,x,y in [("crop_prior",7,27),("mask",5.8,28.2),("crop",4.6,29.4)]:
        d.image("input_"+key,images[key],x,y,12,12)
    d.text(11,49,"5 × 128²")
    levels=[(24,21,20,24,128),(39,28,16,48,64),(54,35,12,96,32),
            (69,41,8,128,16),(84,47,6,128,8),(99,41,8,96,16),
            (114,35,12,48,32),(129,28,16,24,64),(144,21,20,24,128)]
    for index,(x,y,h,channels,resolution) in enumerate(levels):
        d.feature(f"feature{index}",x,y,h)
        d.text(x+3,y+h+5.8,f"{channels}\n{resolution}²")
        if index:
            px,py,ph,*_=levels[index-1]
            d.arrow([(px+6,py+ph/2),(x,y+h/2)],"student",source=f"feature{index-1}",target=f"feature{index}")
    d.arrow([(16.6,35.4),(24,31)],"student",source="input_crop",target="feature0")
    for lane,(left,right) in enumerate([(0,8),(1,7),(2,6),(3,5)]):
        x1,y1,*_=levels[left];x2,y2,*_=levels[right]
        top=14+lane*4
        d.arrow([(x1+3,y1),(x1+3,top),(x2+3,top),(x2+3,y2)],"frozen",source=f"feature{left}",target=f"feature{right}",exit=(.5,0),entry=(.5,0))
    d.image("residual",images["residual"],159,24,16,16)
    d.arrow([(150,31),(159,31)],"student",source="feature8",target="residual")
    d.text(155,27,"1 × 1")
    d.text(167,45,"C_M(q_i)")
    d.highlight(82.8,45.8,9.6,8.4)
    d.highlight(97.8,39.8,9.6,10.4)
    d.text(40,61,"affinity")
    d.text(120,63,"aux")
    d.box("view_head",62,68,45,9,"view","train")
    d.box("shape_head",120,68,54,9,"relative","train")
    d.arrow([(84,50),(80,50),(80,65.5),(84.5,65.5),(84.5,68)],"train",True,source="feature4",target="view_head",exit=(0,.5),entry=(.5,0))
    d.arrow([(147,41),(155,41),(155,68)],"train",True,source="feature8",target="shape_head",exit=(.5,1),entry=(35/54,0))
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir",type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    images = assets()
    for language in ("zh","en"):
        for name,builder in [("architecture_overview",overview),("refiner_detail",detail)]:
            diagram = builder(language,images)
            print(diagram.save(name,args.preview_dir))


if __name__=="__main__":
    main()
