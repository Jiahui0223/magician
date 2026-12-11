"""Fig. 3 V1 -> Excel workbook for redrawing the figure by hand (data + style sheet + two pre-built scatter-with-straight-lines charts).

Needs openpyxl, which the seen2scene env does not have; run with an env that has it (no env is modified), e.g.
    /bsuscratch/jiahuizhang/envs/legoocc/bin/python experiments/cvpr_results/fig/scripts/fig3_v1_xlsx.py
Input: fig/fig3/fig3_v1_excel_data.csv (make_fig3_v1.py). Output: fig/fig3/fig3_v1_excel.xlsx."""
import csv
import os

from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties
from openpyxl.styles import Font, PatternFill

HERE = os.path.dirname(os.path.abspath(__file__))
FIG3 = os.path.join(HERE, "..", "fig3")
# same values as render.STYLE (matplotlib lw is in points = Excel line width in pt)
STY = [("Ours", "D55E00", 2.0, "solid", "实线"), ("MAGICIAN", "555555", 1.5, "dash", "短划线"),
       ("MACARONS", "0072B2", 1.3, "dashDot", "划线-点"), ("Random Walk", "999999", 1.3, "sysDot", "圆点")]


def chart(ws, first_col, title, xt, yt, ymax, n):
    ch = ScatterChart(scatterStyle="line")
    ch.title, ch.style, ch.width, ch.height = title, 2, 9.0, 7.0                       # cm (about 3.5 x 2.75 in, one panel)
    ch.x_axis.title, ch.y_axis.title = xt, yt
    ch.x_axis.scaling.min, ch.x_axis.scaling.max, ch.x_axis.majorUnit = 0, 100, 20
    ch.y_axis.scaling.min, ch.y_axis.scaling.max, ch.y_axis.majorUnit = 0, ymax, 0.2
    ch.x_axis.number_format, ch.y_axis.number_format = "0", "0.0"
    ch.x_axis.delete = ch.y_axis.delete = False                                          # openpyxl >= 3.1 hides axes unless this is set
    ch.x_axis.axPos, ch.y_axis.axPos = "b", "l"
    ch.x_axis.majorTickMark = ch.y_axis.majorTickMark = "out"
    grid = GraphicalProperties(ln=LineProperties(solidFill="E3E3E3", w=6350))           # 0.5 pt
    ch.y_axis.majorGridlines.spPr = grid
    ch.x_axis.majorGridlines = ChartLines(spPr=GraphicalProperties(ln=LineProperties(solidFill="E3E3E3", w=6350)))
    ch.legend.position = "r"
    x = Reference(ws, min_col=1, min_row=2, max_row=n + 1)
    for i, (name, color, w, dash, _) in reversed(list(enumerate(STY))):               # Random first ... Ours last = drawn on top (as in the PNG)
        s = Series(Reference(ws, min_col=first_col + i, min_row=1, max_row=n + 1), x, title_from_data=True)
        s.marker.symbol, s.smooth = "none", False
        s.graphicalProperties.line.solidFill = color
        s.graphicalProperties.line.width = int(round(w * 12700))                         # EMU
        s.graphicalProperties.line.dashStyle = dash
        ch.series.append(s)
    return ch


if __name__ == "__main__":
    rows = list(csv.reader(open(os.path.join(FIG3, "fig3_v1_excel_data.csv"))))
    head, data = rows[0], rows[1:]
    assert head == ["step"] + [f"Coverage {s[0]}" for s in STY] + [f"AUC {s[0]}" for s in STY], head
    wb = Workbook()
    ws = wb.active; ws.title = "data"
    ws.append(head)
    for r in data:
        ws.append([int(r[0])] + [float(v) for v in r[1:]])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col in "BCDEFGHI":
        ws.column_dimensions[col].width = 20
    st = wb.create_sheet("style")
    st.append(["方法", "颜色 HEX", "颜色 RGB", "线宽 (pt)", "Excel 短划线类型", "图例顺序", "绘制顺序（越后越在上层）"])
    for i, (name, color, w, _, zh) in enumerate(STY):
        rgb = ", ".join(str(int(color[k:k + 2], 16)) for k in (0, 2, 4))
        st.append([name, "#" + color, rgb, w, zh, i + 1, 4 - i])
        st.cell(row=i + 2, column=2).fill = PatternFill("solid", fgColor=color)
        st.cell(row=i + 2, column=2).font = Font(color="FFFFFF", bold=True)
    st.append([])
    for line in ["图表类型：插入 → 图表 → X Y（散点图）→ 带直线的散点图（不要选“平滑线”，也不要用“折线图”）。",
                 "(a) X = data!A2:A102（step 0–100），Y = 4 列 Coverage；坐标轴 X 0–100 主单位 20，Y 0–1.0 主单位 0.2。",
                 "(b) X = data!A2:A102（T 0–100），Y = 4 列 AUC；坐标轴 X 0–100 主单位 20，Y 0–0.85（或 0.9）主单位 0.2。AUC@0 = C[0]（T→0 的极限）。",
                 "网格线 #E3E3E3（227, 227, 227）0.5 pt；坐标轴黑色 0.6 pt；去掉上、右边框；无数据标记。",
                 "字体 Times New Roman（原图 STIX，与 Times 等价）：轴标题 / 刻度 9 pt，面板标题 9 pt，图例 7.5 pt。",
                 "原图尺寸：两面板合起来 7.0 × 2.75 in（双栏宽）；单面板约 3.4 × 2.7 in。",
                 "Excel 中后加入的系列画在上层：预建图表按 Random → MACARONS → MAGICIAN → Ours 的顺序加入，所以 Ours 在最上层，但 Excel 图例也会按这个顺序排；想让图例 Ours 在前，可删掉自带图例、用文本框手写。",
                 "(a) 右下角 0–20 步放大小图：Excel 里另做一张 X 0–20、Y 0–0.7 的同样图表叠放上去，或直接省略。"]:
        st.append([line])
    st.column_dimensions["A"].width = 14
    for col in "BCDEFG":
        st.column_dimensions[col].width = 16
    cs = wb.create_sheet("charts")
    n = len(data)
    cs.add_chart(chart(ws, 2, "(a) Coverage vs. step", "Exploration step", "Surface coverage (official)", 1.0, n), "A1")
    cs.add_chart(chart(ws, 6, "(b) Cumulative AUC@T", "Horizon T (steps)", "Cumulative AUC@T", 0.9, n), "K1")
    out = os.path.join(FIG3, "fig3_v1_excel.xlsx")
    wb.save(out)
    print("written", os.path.normpath(out))
