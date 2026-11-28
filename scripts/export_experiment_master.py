"""Local XLSX export after the primary artifact engine stalled on this table."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from PIL import Image, ImageDraw, ImageFont


OUTPUT = Path(__file__).resolve().parents[1] / "results/tables"
FOLDER = OUTPUT / "provenance"
COLUMNS = [
    ("route", "主干路线", 185), ("phase", "实验阶段", 235),
    ("model", "实验配置", 420), ("condition", "划分或条件", 230),
    ("metric", "指标", 300), ("value", "数值", 130),
    ("unit", "单位", 155), ("seed", "随机种子", 100),
    ("record_type", "记录类型", 165), ("dataset", "数据集", 180),
    ("scope", "掩码与评价尺度", 330), ("angle", "角度设定", 290),
    ("distance", "距离修正", 180), ("epoch", "轮次", 95),
    ("aggregation", "汇总方式", 210), ("observations", "车辆观测数", 150),
    ("frames", "帧数", 120), ("independent", "独立车或轨迹数", 175),
    ("group", "原始指标分组", 560), ("note", "说明", 760),
    ("source", "来源文件", 850), ("pointer", "JSON定位或日志行", 850),
    ("id", "记录序号", 105),
]
ROUTES = {
    "ImageNet初始化ResNet18": "ImageNet / ResNet-18",
    "Depth Anything V2 Metric Base": "DA-V2 Metric Base",
    "Depth Anything V2 Metric Small": "DA-V2 Metric Small",
}
INTEGER_UNITS = {"个", "张", "条", "轮", "0否／1是"}


def number_format(row):
    if row["unit"] in INTEGER_UNITS:
        return "#,##0"
    if row["value"] and abs(row["value"]) < 1e-5:
        return "0.000000E+00"
    return "0.000000"


def wrap(text, font, width):
    lines, line = [], ""
    for char in str(text):
        if char == "\n":
            lines.append(line)
            line = ""
            continue
        if line and font.getlength(line + char) > width:
            lines.append(line)
            line = char
        else:
            line += char
    lines.append(line)
    return lines


def render(sheet, first, last, start_column, end_column, destination):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    bold = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 15)
    widths = [COLUMNS[i-1][2] for i in range(start_column, end_column+1)]
    heights = [round(sheet.row_dimensions[i].height * 4/3) for i in range(first, last+1)]
    image = Image.new("RGB", (sum(widths)+2, sum(heights)+2), "white")
    draw = ImageDraw.Draw(image)
    y = 1
    for row, height in zip(range(first,last+1), heights):
        x = 1
        for col, width in zip(range(start_column,end_column+1),widths):
            cell = sheet.cell(row,col)
            header = row == 5
            fill = "#29485A" if header else "#EDF3F7" if row > 5 and row % 2 == 0 else "white"
            draw.rectangle((x,y,x+width,y+height),fill=fill)
            value = cell.value
            if value is not None:
                if isinstance(value,(int,float)):
                    text = f"{value:,.0f}" if cell.number_format == "#,##0" else f"{value:.6E}" if "E+" in cell.number_format else f"{value:.6f}"
                else:
                    text = str(value)
                face = bold if header else font
                lines = wrap(text,face,width-16)
                yy = y + max(5,(height-len(lines)*21)//2)
                for line in lines:
                    xx = x + width - 8 - face.getlength(line) if isinstance(value,(int,float)) else x+8
                    draw.text((xx,yy),line,font=face,fill="white" if header else "#25323B")
                    yy += 21
            x += width
        draw.line((1,y+height,sum(widths),y+height),fill="#D6E0E7")
        y += height
    image.save(destination)


def main():
    data = json.loads((FOLDER/"experiment_data.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    book = Workbook()
    sheet = book.active
    sheet.title = "全部实验"
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 85
    sheet.sheet_properties.tabColor = "29485A"
    sheet["A2"] = "车辆深度实验总表"
    sheet["A2"].font = Font(name="Microsoft YaHei",size=15,bold=True,color="203645")
    sheet["A3"] = f"截至2026-11-28，{data['source_files']}个实验文件，{len(rows):,}条记录。每行一个指标；按主干、条件、种子、指标和记录类型筛选。空白表示源文件未记录。比例保留0–1原值。"
    sheet["A3"].font = Font(name="Microsoft YaHei",size=10,color="5D6B73")
    sheet.row_dimensions[1].height = 9
    sheet.row_dimensions[2].height = 25
    sheet.row_dimensions[3].height = 22
    sheet.row_dimensions[4].height = 9
    for i,(_,label,width) in enumerate(COLUMNS,1):
        cell=sheet.cell(5,i,label)
        cell.font=Font(name="Microsoft YaHei",size=11,bold=True,color="FFFFFF")
        cell.fill=PatternFill("solid",fgColor="29485A")
        cell.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
        cell.border=Border(right=Side(style="thin",color="FFFFFF"))
        sheet.column_dimensions[get_column_letter(i)].width=(width-5)/7
    sheet.row_dimensions[5].height=29
    font=Font(name="Microsoft YaHei",size=11,color="25323B")
    text_alignment=Alignment(vertical="center",wrap_text=True)
    number_alignment=Alignment(horizontal="right",vertical="center")
    measure=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15)
    for i,row in enumerate(rows,6):
        height=29
        for j,(key,_,width) in enumerate(COLUMNS,1):
            value=ROUTES[row[key]] if key=="route" else row.get(key)
            cell=sheet.cell(i,j,value)
            cell.font=font
            numeric=isinstance(value,(int,float))
            cell.alignment=number_alignment if numeric else text_alignment
            if numeric:
                cell.number_format=number_format(row) if key=="value" else "#,##0"
            elif value:
                lines=math.ceil(sum(15 if ord(c)>255 else 7.7 for c in str(value))/(width-18))
                height=max(height,lines*21+10)
        sheet.row_dimensions[i].height=height*3/4
    end=len(rows)+5
    table=Table(displayName="ExperimentsAll",ref=f"A5:W{end}")
    table.tableStyleInfo=TableStyleInfo(name="TableStyleMedium2",showFirstColumn=False,showLastColumn=False,showRowStripes=True,showColumnStripes=False)
    sheet.add_table(table)
    sheet.freeze_panes="C6"
    sheet.print_title_rows="1:5"
    target=OUTPUT/(sys.argv[1] if len(sys.argv)>1 else "全部实验总表.xlsx")
    book.save(target)
    print("XLSX_SAVED",len(rows),flush=True)

    saved=load_workbook(target,data_only=False)
    actual=saved["全部实验"]
    assert saved.sheetnames==["全部实验"]
    assert actual.max_row==end and actual.max_column==23
    assert actual.freeze_panes=="C6"
    assert len(actual.tables)==1 and actual.tables["ExperimentsAll"].ref==f"A5:W{end}"
    errors={"#REF!","#DIV/0!","#VALUE!","#NAME?","#N/A","#NUM!","#NULL!","#SPILL!","#CALC!"}
    for i,row in enumerate(rows,6):
        for j,(key,_,_) in enumerate(COLUMNS,1):
            expected=ROUTES[row[key]] if key=="route" else row.get(key)
            value=actual.cell(i,j).value
            if isinstance(expected,(int,float)):
                assert isinstance(value,(int,float)) and math.isclose(value,expected,rel_tol=1e-14,abs_tol=1e-12),(i,j)
            else:
                assert value==(expected if expected!="" else None),(i,j,value,expected)
            assert actual.cell(i,j).data_type!="f"
            assert not isinstance(value,str) or value not in errors
    history=next(i for i,r in enumerate(rows,6) if r["record_type"]=="逐轮训练")
    render(actual,5,16,1,9,FOLDER/"main_preview.png")
    render(actual,5,12,10,18,FOLDER/"context_preview.png")
    render(actual,5,11,19,23,FOLDER/"source_preview.png")
    render(actual,history,history+8,1,9,FOLDER/"history_preview.png")
    proof=dict(verified=True,authoring_engine="openpyxl fallback after artifact engine stalled",
               worksheets=1,excel_tables=1,metric_rows=len(rows),source_files=data["source_files"],
               all_saved_cells_match_extracted_data=True,all_numbers_typed=True,
               formulas=0,formula_errors=0,freeze_panes="C6",filter_range=f"A5:W{end}",
               first_and_last_rows_checked=True,output_name=target.name,xlsx_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (FOLDER/"workbook_verification.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding="utf-8")
    print("WORKBOOK_VERIFIED",proof,flush=True)


if __name__=="__main__":
    main()
