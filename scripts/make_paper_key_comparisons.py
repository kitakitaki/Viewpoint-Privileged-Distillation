"""Extract the frozen method's paper comparisons, without rerunning experiments."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/tables"
SUPPORT = OUTPUT / "provenance"
V5 = "runs/angle_distill_v5/"
V14 = "runs/depth_anything_v14/"
SOURCES = {}


def read(name):
    SOURCES[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    teachers = read(V5 + "teacher_results.json")
    students = read(V5 + "final_analysis.json")
    extra = read("runs/angle_distill_v6/final_analysis.json")
    real = read("runs/kitti_confirmation_v13/final_analysis.json")
    strong = read(V14 + "strong_evaluation/final_analysis.json")
    external = read(V14 + "external/final_analysis.json")
    original = read(V5 + "frames_test.json")
    predicted = read(V5 + "predicted_test.json")
    intervention = read(V5 + "teacher_angle_intervention.json")
    rows = []

    def add(group, priority, base, scope, method, shape=None, std=None, repeats=3,
            absolute=None, absrel=None, normalized=None, order=None, difference8=None,
            angle="推理无角度", control="", reduction=None, interval=None,
            improved=None, purpose="", source="", pointer="", note=""):
        rows.append(dict(group=group, priority=priority, base=base, scope=scope,
                         method=method, angle=angle, shape=shape, std=std,
                         absolute=absolute, absrel=absrel, normalized=normalized,
                         order=order, difference8=difference8, control=control,
                         reduction=reduction, lower=interval[0] if interval else None,
                         upper=interval[1] if interval else None, repeats=repeats,
                         improved=improved, purpose=purpose, note=note,
                         source=source, pointer=pointer))

    for split, label in (("val", "Scene18验证／真值掩码图块"), ("test", "Scene20左相机／真值掩码图块")):
        b = mean(teachers[str(seed)]["B"][split]["shape_mae_m"] for seed in (42,7,123))
        for mode in ("B", "D"):
            values = [teachers[str(seed)][mode][split]["shape_mae_m"] for seed in (42,7,123)]
            add("1 教师角度诊断", "正文" if split == "test" else "补充", "ImageNet初始化ResNet-18", label,
                "零角对照教师 T_0" if mode == "B" else "角度教师 T_\\alpha", mean(values), stdev(values),
                angle="无角度输入" if mode == "B" else "评价时输入真值角度（教师诊断）",
                control="零角对照教师 T_0" if mode == "D" else "", reduction=1-mean(values)/b if mode == "D" else None,
                purpose="真值角度能否改善同容量教师的车辆形状预测", source=V5+"teacher_results.json",
                pointer=f"seed=42/7/123 → {mode}/{split}/shape_mae_m；均值和样本标准差")

    labels = {"baseline":"直接监督学生", "plain":"零角对照蒸馏学生", "angle":"角度教师蒸馏学生（最终方法）"}
    for split, label in (("test","Scene20左相机／真值掩码图块"),("right","Scene20右相机／真值掩码图块"),("view15","Scene20额外15°方向／真值掩码图块")):
        values = extra["results"][split] if split == "view15" else students["results"][split]
        for kind in ("baseline","plain","angle"):
            r = values["stats"][kind]
            c = values["angle_vs_plain"] if kind == "angle" else None
            add("2 学生蒸馏核心", "正文" if split != "view15" else "补充", "ImageNet初始化ResNet-18", label, labels[kind],
                r["mean"],r["std"],difference8=r["difference8_mae_m"],
                control="零角对照蒸馏学生" if c else "", reduction=1-r["mean"]/values["stats"]["plain"]["mean"] if c else None,
                interval=c["track_cluster_interval_95_m"] if c else None,
                improved=sum(r["seeds"][str(s)] < values["stats"]["plain"]["seeds"][str(s)] for s in (42,7,123)) if c else None,
                purpose="隔离一般蒸馏收益与教师角度信息的额外收益",
                source="runs/angle_distill_v6/final_analysis.json" if split=="view15" else V5+"final_analysis.json",
                pointer=f"results/{split}/stats/{kind}",note="所有学生共享 T_0 视觉初始化、反射增强和15轮后续训练；角度教师蒸馏相对零角对照的95%区间按轨迹聚类。")

    for mode, data in (("原图真值掩码／837帧",original),("原图预测掩码／120固定帧",predicted)):
        for kind in ("baseline","plain","angle"):
            r=data[kind]
            add("3 部署口径核验", "正文精简或补充", "ImageNet初始化ResNet-18",mode,labels[kind],
                r["shape_mae_m"],repeats=1,absolute=r.get("absolute_mae_m"),absrel=r["full_absrel"],difference8=r["difference8_mae_m"],
                control="零角对照蒸馏学生" if kind=="angle" else "",
                reduction=1-r["shape_mae_m"]/data["plain"]["shape_mae_m"] if kind=="angle" else None,
                purpose="推理使用预测掩码后，形状收益与整图AbsRel如何变化",
                source=V5+("frames_test.json" if data is original else "predicted_test.json"),pointer=kind,
                note="仅种子42，未当作三种子均值；两种掩码的帧集合不同。")

    for kind, label in (("direct","直接监督学生"),("studentB","零角对照蒸馏学生"),("studentD","角度教师蒸馏学生")):
        r=strong["results"][f"{kind}_preserve_mean"]
        c=strong["comparisons"]["studentD_vs_studentB_preserve_mean"]["shape_mae_m"] if kind=="studentD" else None
        add("4 强主干角度对照", "正文", "Depth Anything V2 Metric Base", "KITTI627车／原图激光点／均值保持",label,
            r["shape_mae_m"],r["seed_std"]["shape_mae_m"],absolute=r["absolute_mae_m"],normalized=r["normalized_shape_mae"],order=r["depth_order_accuracy"],
            control="零角对照蒸馏学生" if c else "",reduction=c["relative_reduction"] if c else None,
            interval=c["image_cluster_interval_95_m"] if c else None,improved=c["improved_seeds"] if c else None,
            purpose="角度蒸馏在强深度先验上是否仍有额外收益",source=V14+"strong_evaluation/final_analysis.json",
            pointer=f"results/{kind}_preserve_mean",note="角度教师蒸馏相对直接监督形状误差增加0.57%，相对零角对照增加0.98%。")

    real_labels={"base":"原D蒸馏学生", "none":"无额外数据融合", "vkitti":"额外道路数据融合", "real":"3DRealCar重投影融合"}
    for kind in real_labels:
        r=real["results"][kind]
        c=real["comparisons"]["vkitti"] if kind=="real" else None
        add("5 真实数据额外贡献", "正文", "ImageNet初始化ResNet-18", "KITTI627车／128图块激光采样（v13）",real_labels[kind],
            r["mean_shape_mae_m"],r["std_shape_mae_m"],normalized=r["normalized_shape_mae"],order=r["depth_order_accuracy"],
            control="额外道路数据融合" if c else "",reduction=c["relative_shape_reduction"] if c else None,
            interval=c["image_cluster_interval_95_m"] if c else None,improved=c["real_improved_seeds"] if c else None,
            purpose="真实多视角数据是否超过等预算额外道路数据",source="runs/kitti_confirmation_v13/final_analysis.json",
            pointer=f"results/{kind}",note="本组为图块激光点采样；与下一组原图回填评分分开比较。真实组相对无额外数据形状误差下降1.01%。")
    for kind, label in (("aux_none","无额外数据融合"),("aux_vkitti","额外道路数据融合"),("aux_real","3DRealCar重投影融合")):
        r=strong["results"][f"{kind}_preserve_mean"]
        c=strong["comparisons"]["real_vs_aux_vkitti_preserve_mean"]["shape_mae_m"] if kind=="aux_real" else None
        add("5 真实数据额外贡献", "正文", "Depth Anything V2 Metric Base", "KITTI627车／原图激光点／均值保持",label,
            r["shape_mae_m"],r["seed_std"]["shape_mae_m"],absolute=r["absolute_mae_m"],normalized=r["normalized_shape_mae"],order=r["depth_order_accuracy"],
            control="额外道路数据融合" if c else "",reduction=c["relative_reduction"] if c else None,
            interval=c["image_cluster_interval_95_m"] if c else None,improved=c["improved_seeds"] if c else None,
            purpose="真实数据收益是否在另一主干上重复出现",source=V14+"strong_evaluation/final_analysis.json",
            pointer=f"results/{kind}_preserve_mean",note="真实组相对无额外数据下降1.12%，相对额外道路下降1.06%，均为3/3种子改善。")

    for kind,label,base in (("current","原整图深度","ImageNet初始化ResNet-18"),("ours_v12","原完整方案","ImageNet初始化ResNet-18"),("vits","官方Small原始输出","DA-V2 Metric Small"),("vitb","官方Base原始输出","DA-V2 Metric Base")):
        r=external[kind]
        add("6 整套系统性能", "正文",base,"KITTI627车／原图激光点",label,r["shape_mae_m"],
            repeats=3 if kind=="ours_v12" else 1,absolute=r["absolute_mae_m"],absrel=r["absrel"],normalized=r["normalized_shape_mae"],order=r["depth_order_accuracy"],
            purpose="同一原图参考点上的外部通用深度基线对比",source=V14+"external/final_analysis.json",pointer=kind)
    for kind,label in (("flat_car","每车常数深度"),("mean_only_shared_distance","仅距离修正"),("direct_shared_distance","普通细化+共享距离"),("aux_real_shared_distance","完整方案：真实融合+共享距离")):
        r=strong["results"][kind]
        add("6 整套系统性能", "正文","Depth Anything V2 Metric Base","KITTI627车／原图激光点",label,r["shape_mae_m"],
            std=r.get("seed_std",{}).get("shape_mae_m"),repeats=1 if kind in {"flat_car","mean_only_shared_distance"} else 3,
            absolute=r["absolute_mae_m"],absrel=r["absrel"],normalized=r["normalized_shape_mae"],order=r["depth_order_accuracy"],
            purpose="分离车辆细化、整车距离与真实数据的作用",source=V14+"strong_evaluation/final_analysis.json",pointer=f"results/{kind}",
            note="33.47%的绝对MAE下降为完整系统相对Base的结果。")

    for mode,label in (("true","正确真值角度"),("zero","角度通道置零"),("opposite","相反角度"),("shuffled","打乱角度")):
        add("7 角度输入干预", "补充", "ImageNet初始化ResNet-18", "Scene18验证／固定角度教师 T_\\alpha／种子42",label,
            intervention[mode],repeats=1,angle="教师诊断时改变角度输入",
            purpose="固定网络参数时，教师是否实际使用了角度输入",source=V5+"teacher_angle_intervention.json",pointer=mode)

    SUPPORT.mkdir(parents=True,exist_ok=True)
    (SUPPORT/"paper_key_comparisons.json").write_text(json.dumps(dict(rows=rows,sources=SOURCES),ensure_ascii=False,indent=2),encoding="utf-8")
    export(rows)
    print("PAPER_KEY_COMPARISONS",len(rows),dict(Counter(r["group"] for r in rows)))


def export(rows):
    columns=[("group","比较组",25),("base","深度主干",33),("method","方法",43),("shape","形状MAE/m",18),
             ("std","种子标准差/m",19),("absolute","车辆绝对MAE/m",21),("scope","评价集与口径",55),("priority","正文或补充",18),
             ("difference8","8像素深度差MAE/m",25),("absrel","AbsRel（原记录口径）",28),("normalized","归一化形状MAE",22),
             ("order","深度次序准确率",22),("angle","评价时角度输入",48),("control","相对对照",33),("reduction","形状误差相对下降",26),
             ("lower","95%差值区间下限/m",26),("upper","95%差值区间上限/m",26),("improved","改善种子数",18),
             ("repeats","训练种子或固定评价次数",30),("purpose","论文要回答的问题",65),("note","说明",105),
             ("source","来源文件",85),("pointer","来源定位",90)]
    book=Workbook();sheet=book.active;sheet.title="论文关键对比";sheet.sheet_view.showGridLines=False
    sheet["A2"]="最终蒸馏方案的论文关键对比";sheet["A2"].font=Font(name="Microsoft YaHei",size=15,bold=True)
    sheet["A3"]="最终配置：共享 T_0 视觉初始化、学生水平翻转；教师原图输出与空间亲和关系映射到学生坐标；几何蒸馏权重0.1、亲和权重0.5；部署为五通道无角度网络。"
    sheet["A4"]="均值与标准差来自3个随机种子，单种子诊断另标次数。不同评价口径分别比较；相对下降为负表示误差增加；空白表示未记录。"
    sheet.row_dimensions[2].height=27;sheet.row_dimensions[3].height=23;sheet.row_dimensions[4].height=23;sheet.row_dimensions[6].height=31
    for j,(_,title,width) in enumerate(columns,1):
        c=sheet.cell(6,j,title);c.font=Font(name="Microsoft YaHei",size=11,bold=True,color="FFFFFF");c.fill=PatternFill("solid",fgColor="29485A")
        c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True);sheet.column_dimensions[get_column_letter(j)].width=width
    for i,r in enumerate(rows,7):
        height=32
        for j,(key,_,_) in enumerate(columns,1):
            value=r.get(key);c=sheet.cell(i,j,value);c.font=Font(name="Microsoft YaHei",size=11)
            c.alignment=Alignment(vertical="center",wrap_text=True,horizontal="right" if isinstance(value,(int,float)) else "left")
            if isinstance(value,(int,float)):
                c.number_format="0.00%" if key=="reduction" else "0" if key in {"repeats","improved"} else "0.000000"
            elif value:
                width=columns[j-1][2]*7-14
                text_width=sum(15 if ord(char)>255 else 7.7 for char in value)
                height=max(height,math.ceil(text_width/width)*21+10)
        sheet.row_dimensions[i].height=height*3/4
    end=len(rows)+6;tab=Table(displayName="PaperKeyComparisons",ref=f"A6:W{end}");tab.tableStyleInfo=TableStyleInfo(name="TableStyleMedium2",showRowStripes=True)
    sheet.add_table(tab);sheet.freeze_panes="D7"
    target=OUTPUT/"论文关键对比.xlsx";book.save(target)
    saved=load_workbook(target);actual=saved.active
    assert len(saved.sheetnames)==1 and actual.max_row==end and actual.freeze_panes=="D7"
    for i,r in enumerate(rows,7):
        for j,(key,_,_) in enumerate(columns,1):
            v=actual.cell(i,j).value;e=r.get(key)
            if isinstance(e,(int,float)):assert abs(v-e)<1e-12
            else:assert v==(e if e!="" else None)
    # Render the compact data columns from the saved workbook for layout review.
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15);bold=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",15)
    widths=[185,230,330,145,155,165,360,120]
    preview_rows=list(range(6,min(end,16)+1))
    heights=[round(actual.row_dimensions[row].height*4/3) for row in preview_rows]
    preview=Image.new("RGB",(sum(widths),sum(heights)),"white");draw=ImageDraw.Draw(preview)
    y=0
    for ii,(row,h) in enumerate(zip(preview_rows,heights)):
        x=0
        for col,w in enumerate(widths,1):
            header=ii==0;draw.rectangle((x,y,x+w,y+h),fill="#29485A" if header else "#EDF3F7" if ii%2 else "white")
            cell=actual.cell(row,col);v=cell.value
            text="" if v is None else f"{v:.6f}" if isinstance(v,float) else str(v)
            face=bold if header else font;lines=[];line=""
            for char in text:
                if line and face.getlength(line+char)>w-16:lines.append(line);line=char
                else:line+=char
            lines.append(line)
            for k,line in enumerate(lines):draw.text((x+8,y+8+k*20),line,font=face,fill="white" if header else "#25323B")
            x+=w
        y+=h
    preview.save(SUPPORT/"paper_key_preview.png")
    proof=dict(verified=True,rows=len(rows),worksheets=1,tables=1,saved_values_match_sources=True,xlsx_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (SUPPORT/"paper_key_verification.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
