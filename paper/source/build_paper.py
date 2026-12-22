# -*- coding: utf-8 -*-
import os, re, sys, json, tempfile
sys.path.insert(0, os.path.dirname(__file__))
from refs import REFS
from tables import TABLES
import meta

from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(tempfile.gettempdir(), 'visiontrust_paper.docx')
FIG = os.path.join(HERE, 'figures')
BODY = open(os.path.join(HERE, 'body.md'), encoding='utf-8').read()

INK = RGBColor(0x14, 0x2C, 0x33)
TEAL = RGBColor(0x0B, 0x56, 0x58)
MUTED = RGBColor(0x6F, 0x7E, 0x77)
CORAL = RGBColor(0xB5, 0x4E, 0x37)

# ---------- citation numbering in reading order (body + tables) ----------
order = []
def add_keys(s):
    for m in re.finditer(r'\[\[([^\]]+)\]\]', s):
        for k in m.group(1).split(','):
            k = k.strip()
            if k not in REFS:
                raise KeyError('Unknown citation key: ' + k)
            if k not in order:
                order.append(k)
scan = re.compile(r'\[\[([^\]]+)\]\]|\[TABLE:([a-z0-9_]+)\]')
for m in scan.finditer(BODY):
    if m.group(1):
        add_keys(m.group(0))
    else:
        t = TABLES[m.group(2)]
        for row in t['rows']:
            for cell in row:
                add_keys(cell)
missing = [k for k in REFS if k not in order]
if missing:
    raise ValueError('Uncited refs: ' + ', '.join(missing))
NUM = {k: i + 1 for i, k in enumerate(order)}

def cite_text(keys):
    nums = sorted(NUM[k.strip()] for k in keys.split(','))
    parts = []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f'{nums[i]}-{nums[j]}')
        else:
            parts.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return '[' + ','.join(parts) + ']'

# ---------- docx low-level helpers ----------
def set_run_font(run, size=10.5, cn='宋体', en='Times New Roman', bold=False, italic=False, color=None, superscript=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    if superscript:
        run.font.superscript = True
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)
    rFonts.set(qn('w:eastAsia'), cn)

def add_inline(par, text, size=10.5, cn='宋体', en='Times New Roman', color=None, bold=False):
    # support **bold** and [[cite]]; citation is superscript
    text = text.replace('`', '')
    for part in re.split(r'(\*\*.*?\*\*|\[\[[^\]]+\]\])', text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            r = par.add_run(part[2:-2])
            set_run_font(r, size=size, cn=cn, en=en, bold=True, color=color)
        elif part.startswith('[[') and part.endswith(']]'):
            r = par.add_run(cite_text(part[2:-2]))
            set_run_font(r, size=max(6.2, size - 2.1), cn=cn, en=en, color=color, superscript=True)
        else:
            r = par.add_run(part)
            set_run_font(r, size=size, cn=cn, en=en, bold=bold, color=color)

def set_border(par, edge='bottom', color='BDB5A5', sz=6, space=6):
    pPr = par._p.get_or_add_pPr()
    pBdr = pPr.find(qn('w:pBdr'))
    if pBdr is None:
        pBdr = OxmlElement('w:pBdr'); pPr.append(pBdr)
    e = OxmlElement('w:' + edge)
    e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:space'), str(space)); e.set(qn('w:color'), color)
    pBdr.append(e)

def fmt_par(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first=0, before=0, after=0, line=1.35, keep=False, left=0, right=0):
    pf = p.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Pt(first)
    pf.left_indent = Cm(left)
    pf.right_indent = Cm(right)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep
    pf.widow_control = True
    return p

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear'); shd.set(qn('w:color'), 'auto'); shd.set(qn('w:fill'), fill)
    tcPr.append(shd)

def set_cell_margins(cell, top=45, start=60, bottom=45, end=60):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for k, v in [('top', top), ('start', start), ('bottom', bottom), ('end', end)]:
        el = OxmlElement('w:' + k); el.set(qn('w:w'), str(v)); el.set(qn('w:type'), 'dxa'); tcMar.append(el)
    tcPr.append(tcMar)

def set_table_borders(table, color='C6BFB0', sz=4):
    tblPr = table._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        el = OxmlElement('w:' + edge)
        el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), str(sz)); el.set(qn('w:space'), '0'); el.set(qn('w:color'), color)
        borders.append(el)
    tblPr.append(borders)
    layout = OxmlElement('w:tblLayout'); layout.set(qn('w:type'), 'fixed'); tblPr.append(layout)

def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement('w:tblHeader'); h.set(qn('w:val'), 'true'); trPr.append(h)

def add_field(par, instr, size=8.5, color=RGBColor(0x77,0x7A,0x72)):
    r1 = par.add_run(); set_run_font(r1, size=size, color=color)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'begin'); r1._r.append(fc)
    r2 = par.add_run(); set_run_font(r2, size=size, color=color)
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = ' ' + instr + ' '; r2._r.append(it)
    r3 = par.add_run(); set_run_font(r3, size=size, color=color)
    fc2 = OxmlElement('w:fldChar'); fc2.set(qn('w:fldCharType'), 'separate'); r3._r.append(fc2)
    r4 = par.add_run('1'); set_run_font(r4, size=size, color=color)
    r5 = par.add_run(); set_run_font(r5, size=size, color=color)
    fc3 = OxmlElement('w:fldChar'); fc3.set(qn('w:fldCharType'), 'end'); r5._r.append(fc3)

# ---------- document setup ----------
doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
sec.left_margin = Cm(2.4); sec.right_margin = Cm(2.4); sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0)
sec.header_distance = Cm(1.1); sec.footer_distance = Cm(1.1)

normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'; normal.font.size = Pt(10.5)
normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '宋体')
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.line_spacing = 1.25

# ---------- cover ----------
def cover_line(text='', size=12, bold=False, cn='宋体', align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, line=1.2, color=None):
    p = doc.add_paragraph(); fmt_par(p, align=align, before=before, after=after, line=line)
    if text:
        r = p.add_run(text); set_run_font(r, size=size, cn=cn, bold=bold, color=color)
    return p

cover_line('', size=10, before=8)
cover_line('《人工智能》期末课程论文', size=24, bold=True, cn='宋体', before=12, after=26, line=1.2)
for title_line in meta.TITLE_COVER_LINES:
    p = cover_line(title_line, size=22, bold=True, cn='黑体', line=1.45, after=0)
p = cover_line('', size=8, before=8, after=0)
set_border(p, 'bottom', color='9E8C6A', sz=8, space=1)
cover_line('', size=12, before=16)

def field_line(label, value, value_size=15, value_bold=True):
    p = doc.add_paragraph(); fmt_par(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=8, line=1.45, left=2.0)
    r = p.add_run(label); set_run_font(r, size=15, cn='宋体', bold=True)
    r2 = p.add_run(value); set_run_font(r2, size=value_size, cn='宋体', bold=value_bold)
    return p

# use full-width spaces after labels for aligned cover fields
field_line('学    院：', '数学与信息学院（软件学院）', value_size=14)
field_line('专    业：', '软件工程', value_size=14)
field_line('姓    名：', '冯煜明', value_size=14)
field_line('学    号：', meta.STUDENT_ID, value_size=14)
field_line('指导教师：', meta.ADVISOR, value_size=14)
p = doc.add_paragraph(); fmt_par(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=8, line=1.35, left=2.0)
r = p.add_run('Github网址：'); set_run_font(r, size=15, cn='宋体', bold=True)
r2 = p.add_run(meta.GITHUB); set_run_font(r2, size=11.2, cn='宋体', en='Times New Roman', bold=False, color=TEAL)
field_line('拟投期刊：', meta.JOURNAL, value_size=13.5)
field_line('提交日期：', meta.DATE_CN, value_size=14)

# blank room to visually balance cover
for _ in range(2):
    cover_line('', size=10, before=0, after=0)

# cover footer deliberately has no page number

# ---------- body section ----------
body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
body_sec.page_width = Cm(21.0); body_sec.page_height = Cm(29.7)
body_sec.left_margin = Cm(2.4); body_sec.right_margin = Cm(2.4); body_sec.top_margin = Cm(2.2); body_sec.bottom_margin = Cm(2.0)
body_sec.header_distance = Cm(1.1); body_sec.footer_distance = Cm(1.1)
body_sec.header.is_linked_to_previous = False
body_sec.footer.is_linked_to_previous = False
hp = body_sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = hp.add_run('《人工智能》期末课程论文  ·  VisionTrust 可信视觉推理')
set_run_font(r, size=8, cn='宋体', color=RGBColor(0x8C,0x8A,0x80))
set_border(hp, 'bottom', color='D8D0C0', sz=4, space=2)
fp = body_sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run('— '); set_run_font(r, size=8.5, color=RGBColor(0x7A,0x7C,0x73))
add_field(fp, 'PAGE')
r = fp.add_run(' —'); set_run_font(r, size=8.5, color=RGBColor(0x7A,0x7C,0x73))
# restart page numbering at 1 on body
sectPr = body_sec._sectPr
pg = OxmlElement('w:pgNumType'); pg.set(qn('w:start'), '1'); sectPr.append(pg)

# front matter
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=7, line=1.25)
r = p.add_run(meta.TITLE_CN); set_run_font(r, size=18, cn='黑体', bold=True, color=INK)

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2, line=1.3)
r = p.add_run(meta.AUTHOR); set_run_font(r, size=11.5, cn='宋体', bold=True)
r = p.add_run('  ' + meta.EMAIL); set_run_font(r, size=9.5, cn='宋体', en='Times New Roman', color=MUTED)

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=8, line=1.3)
r = p.add_run('（' + meta.AFFILIATION + '）'); set_run_font(r, size=9.5, cn='宋体', color=INK)

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=5, after=3, line=1.38, left=0.15, right=0.15)
r = p.add_run('摘  要：'); set_run_font(r, size=9, cn='黑体', bold=True)
add_inline(p, meta.ABSTRACT_CN, size=9, cn='宋体')

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3, line=1.38, left=0.15, right=0.15)
r = p.add_run('关键词：'); set_run_font(r, size=9, cn='黑体', bold=True)
add_inline(p, meta.KEYWORDS_CN, size=9, cn='宋体')

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=0, after=10, line=1.3, left=0.15, right=0.15)
r = p.add_run('中图分类号：' + meta.CLC + '        文献标志码：' + meta.DOC_CODE); set_run_font(r, size=9, cn='宋体')
set_border(p, 'bottom', color='B9B1A0', sz=5, space=4)

p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, line=1.3)
r = p.add_run(meta.TITLE_EN); set_run_font(r, size=13, cn='Times New Roman', en='Times New Roman', bold=True, color=INK)
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=1, line=1.3)
r = p.add_run(meta.AUTHOR_EN); set_run_font(r, size=10, cn='Times New Roman', en='Times New Roman', bold=True)
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=8, line=1.25)
r = p.add_run('(' + meta.AFFILIATION_EN + ')'); set_run_font(r, size=9, cn='Times New Roman', en='Times New Roman')
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3, line=1.3, left=0.1, right=0.1)
r = p.add_run('Abstract: '); set_run_font(r, size=9, en='Times New Roman', bold=True)
r = p.add_run(meta.ABSTRACT_EN); set_run_font(r, size=9, en='Times New Roman')
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=9, line=1.3, left=0.1, right=0.1)
r = p.add_run('Keywords: '); set_run_font(r, size=9, en='Times New Roman', bold=True)
r = p.add_run(meta.KEYWORDS_EN); set_run_font(r, size=9, en='Times New Roman')

# ---------- builders for figures/tables ----------
FIG_CAPTIONS = {
 'fig1': '图 1  可信推理技术的四阶段演进：从符号规则到检索增强与幻觉抑制',
 'fig2': '图 2  四维统一分类框架 M=(R, I, K, V) 与可信视觉推理参考流程',
 'fig3': '图 3  VisionTrust 前后端架构、数据流与证据流',
 'fig4': '图 4  VisionTrust 推理工作台真实运行截图（BloodMNIST 3-way 5-shot）',
 'fig5': '图 5  声明核验的真实输出：一致声明得到证据支持（A）；越界诊断被拦截（B）',
}
FIG_WIDTH = {'fig1': 6.28, 'fig2': 6.28, 'fig3': 6.28, 'fig4': 5.72, 'fig5': 4.95}

def add_figure(key):
    p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=2, line=1.0, keep=True)
    r = p.add_run(); r.add_picture(os.path.join(FIG, key + '.png'), width=Inches(FIG_WIDTH[key]))
    p2 = doc.add_paragraph(); fmt_par(p2, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=10, line=1.25, keep=False)
    r2 = p2.add_run(FIG_CAPTIONS[key]); set_run_font(r2, size=8.5, cn='宋体', bold=True, color=TEAL)

def add_table(key):
    t = TABLES[key]
    cap = doc.add_paragraph(); fmt_par(cap, WD_ALIGN_PARAGRAPH.CENTER, before=9, after=4, line=1.25, keep=True)
    r = cap.add_run(t['caption']); set_run_font(r, size=8.7, cn='宋体', bold=True, color=INK)
    ncol = len(t['header']); nrow = len(t['rows']) + 1
    table = doc.add_table(rows=nrow, cols=ncol)
    table.style = 'Table Grid'; table.alignment = WD_TABLE_ALIGNMENT.CENTER; table.autofit = False
    set_table_borders(table)
    totalw = 6.28
    widths = [w * totalw / sum(t['widths']) for w in t['widths']]
    # header
    for j, h in enumerate(t['header']):
        cell = table.cell(0, j); cell.width = Inches(widths[j]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade(cell, '153D42'); set_cell_margins(cell)
        p = cell.paragraphs[0]; fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, line=1.15)
        r = p.add_run(h); set_run_font(r, size=7.8, cn='黑体', bold=True, color=RGBColor(0xFC, 0xF8, 0xEA))
    set_repeat_header(table.rows[0])
    for i, row in enumerate(t['rows'], start=1):
        for j, val in enumerate(row):
            cell = table.cell(i, j); cell.width = Inches(widths[j]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            shade(cell, 'F5F1E7' if i % 2 == 0 else 'FFFDF8'); set_cell_margins(cell)
            p = cell.paragraphs[0]; fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT if j else WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, line=1.2)
            if j == 0:
                add_inline(p, val, size=7.6, cn='宋体', color=TEAL, bold=True)
            else:
                add_inline(p, val, size=7.6, cn='宋体', color=INK)
    # small note after table
    note = doc.add_paragraph(); fmt_par(note, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=8, line=1.25)
    r = note.add_run('注：表中结果为仓库内既有实验记录的原文数值；P1 的最高值并非系统默认权重，详见 5.4 节。' if key == 't5' else '')
    set_run_font(r, size=8, cn='宋体', color=MUTED)

# ---------- main body ----------
def add_h1(text):
    p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=14, after=6, line=1.25, keep=True)
    r = p.add_run(text); set_run_font(r, size=12.4, cn='黑体', bold=True, color=INK)

def add_h2(text):
    p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=9, after=4, line=1.25, keep=True)
    r = p.add_run(text); set_run_font(r, size=10.8, cn='黑体', bold=True, color=TEAL)

def add_body(text):
    p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=2.5, line=1.42, first=21)
    add_inline(p, text, size=10.5, cn='宋体')

for raw in BODY.splitlines():
    line = raw.strip()
    if not line:
        continue
    if line.startswith('## '):
        add_h2(line[3:].strip())
    elif line.startswith('# '):
        add_h1(line[2:].strip())
    elif line.startswith('[FIG:'):
        add_figure(line[5:-1].strip())
    elif line.startswith('[TABLE:'):
        add_table(line[7:-1].strip())
    else:
        add_body(line)

# availability statement
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=11, after=4, line=1.4, first=0, left=0.0, right=0.0)
r = p.add_run('数据与代码可用性声明：'); set_run_font(r, size=9.5, cn='黑体', bold=True, color=TEAL)
add_inline(p, '项目源代码、复现说明、实验原始数据与演示视频见 ' + meta.GITHUB + '。仓库采用 MIT 许可证；BloodMNIST 数据遵循 CC BY 4.0，引用信息见参考文献。', size=9.5, cn='宋体')
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=4, line=1.35)
r = p.add_run('致谢：'); set_run_font(r, size=9.5, cn='黑体', bold=True)
r = p.add_run('感谢《人工智能》课程任课教师王美华老师的课程讲授。文中的疏漏与不足由作者负责。'); set_run_font(r, size=9.5, cn='宋体')

# references
p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=14, after=7, line=1.25, keep=True)
r = p.add_run('参 考 文 献'); set_run_font(r, size=12.4, cn='黑体', bold=True, color=INK)
set_border(p, 'bottom', color='B9B1A0', sz=5, space=3)
for k in order:
    n = NUM[k]
    p = doc.add_paragraph(); fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=1.4, line=1.12, left=0.62, first=-0.62)
    r = p.add_run(f'[{n}]  '); set_run_font(r, size=8.6, en='Times New Roman', cn='宋体')
    r2 = p.add_run(REFS[k]); set_run_font(r2, size=8.6, en='Times New Roman', cn='宋体')

# core properties
doc.core_properties.title = meta.TITLE_CN
doc.core_properties.author = meta.AUTHOR
doc.core_properties.subject = '《人工智能》期末课程论文 · 主线 B 综述'
doc.core_properties.keywords = meta.KEYWORDS_CN
doc.core_properties.comments = 'VisionTrust 可信视觉推理课程论文；非医疗器械。'

doc.save(OUT)
info = {'output': OUT, 'refs_in_order': [k for k in order], 'num_refs': len(order), 'figures': len(FIG_CAPTIONS), 'tables': len(TABLES), 'body_chars': len(BODY), 'han_chars': len(re.findall(r'[\u4e00-\u9fff]', BODY))}
print(json.dumps(info, ensure_ascii=False))
