"""Turn the editable proposal source into a Word file with native tables and linked footnotes.

Run with python-docx installed. Refuses to overwrite an edited draft.
Only the small Markdown subset used in this proposal is supported.
"""
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import XmlPart
from docx.shared import Inches, Pt, RGBColor

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
FONT = "Times New Roman"
BLACK = RGBColor.from_string("000000")
SLATE = RGBColor.from_string("394C5E")
WIDTHS = {
    "Selection rule": (2.30,1.01,1.09,1.12,.98),
    "Training data": (1.76,1.16,1.27,1.20,1.11),
    "Strategy": (2.33,1.19,1.02,.96,1.00),
    "Stage": (1.02,3.46,2.02),
}


def node(parent, tag, **kwargs):
    element = OxmlElement("w:"+tag)
    for key, value in kwargs.items():
        element.set(qn("w:"+key), str(value))
    parent.append(element)
    return element


def font(style, size, color=BLACK, bold=False, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.color.rgb = color
    style.font.bold = bold
    style.font.italic = italic
    props = style.element.get_or_add_rPr()
    f = props.find(qn("w:rFonts"))
    for key in list(f.attrib):
        if "theme" in key.lower():
            del f.attrib[key]
    for key in ("ascii","hAnsi","cs","eastAsia"):
        f.set(qn("w:"+key),FONT)
    for tag in ("spacing","kern"):
        for e in props.findall(qn("w:"+tag)):
            props.remove(e)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width,sec.page_height = Inches(8.5),Inches(11)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
    sec.header_distance,sec.footer_distance=Inches(.47),Inches(.49)
    for name,size,before,after in [
        ("Normal",12,0,6),("Title",19,0,7),("Heading 1",17,0,8),("Heading 2",14,10,4),
        ("Caption",10.5,5,6),("Header",10,0,0),("Footer",10,0,0),("Footnote Text",10,2,0),
        ("Data cell",11,0,0),("Intro",12,0,8)]:
        style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        font(style,size,SLATE if name in ("Header","Footer","Caption") else BLACK,
             name in ("Title","Heading 1","Heading 2"), name=="Intro")
        fmt=style.paragraph_format
        fmt.line_spacing=1.1 if name in ("Normal","Intro") else 1.
        fmt.space_before,fmt.space_after=Pt(before),Pt(after)
        fmt.keep_with_next=name.startswith("Heading") or name=="Title"
        fmt.widow_control=True
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
    for name in ("Header","Footer"):
        tabs=doc.styles[name].paragraph_format.tab_stops
        tabs.clear_all()
        tabs.add_tab_stop(Inches(6.5),WD_TAB_ALIGNMENT.RIGHT)
    marker = doc.styles.add_style("Footnote Reference",WD_STYLE_TYPE.CHARACTER)
    marker.font.name=FONT
    marker.font.superscript=True
    p=sec.header.paragraphs[0]
    p.add_run("TD Model     /     Research proposal")
    p.add_run().add_tab()
    p.add_run("27 December 2026")
    p=sec.footer.paragraphs[0]
    p.add_run("Ganesh Talluri     /     Working draft")
    p.add_run().add_tab()
    node(p._p,"fldSimple",instr="PAGE")
    doc.core_properties.author="Ganesh Talluri"
    doc.core_properties.comments=""
    doc.core_properties.created=doc.core_properties.modified=datetime(2026,12,27,tzinfo=timezone.utc)


def notes_part(doc):
    body = parse_xml(f'<w:footnotes xmlns:w="{W}" xmlns:r="{R}"/>')
    for n,kind in [(-1,"separator"),(0,"continuationSeparator")]:
        f = node(body,"footnote",id=n,type=kind)
        node(node(node(f,"p"),"r"),kind)
    part = XmlPart(PackURI("/word/footnotes.xml"),CT.WML_FOOTNOTES,body,doc.part.package)
    doc.part.relate_to(part,RT.FOOTNOTES)
    return part


def note(doc, part, p, index, citation):
    rid = doc.styles["Footnote Reference"].style_id
    node(p.add_run(style="Footnote Reference")._r,"footnoteReference",id=index)
    f = node(part.element,"footnote",id=index)
    para = node(f,"p")
    node(node(para,"pPr"),"pStyle",val=doc.styles["Footnote Text"].style_id)
    ref = node(para,"r")
    node(node(ref,"rPr"),"rStyle",val=rid)
    node(ref,"footnoteRef")
    for item in re.split(r"(\[[^\]]+\]\(https://[^)]+\))"," "+citation):
        if not item:
            continue
        link = re.fullmatch(r"\[([^\]]+)\]\((https://[^)]+)\)",item)
        dest = para
        if link:
            dest=node(para,"hyperlink")
            dest.set(qn("r:id"),part.relate_to(link[2],RT.HYPERLINK,is_external=True))
        run = node(dest,"r")
        if link:
            props=node(run,"rPr")
            node(props,"color",val="204E72")
            node(props,"u",val="single")
        text=node(run,"t")
        text.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
        text.text = link[1] if link else item


def table(doc, rows):
    widths = WIDTHS[rows[0][0]]
    assert abs(sum(widths)-6.5)<.001
    tab=doc.add_table(rows=0,cols=len(widths))
    tab.autofit=False
    for col,w in zip(tab.columns,widths):
        col.width=Inches(w)
    borders=node(tab._tbl.tblPr,"tblBorders")
    for edge in ("top","bottom","insideH","left","right","insideV"):
        node(borders,edge,val="single",sz=4,color="D9D9D9")
    margins=node(tab._tbl.tblPr,"tblCellMar")
    for edge,v in (("top",66),("bottom",66),("left",86),("right",86)):
        node(margins,edge,w=v,type="dxa")
    for k,line in enumerate(rows):
        assert len(line)==len(widths),line
        row=tab.add_row()
        pr=row._tr.get_or_add_trPr()
        node(pr,"cantSplit")
        if not k:
            node(pr,"tblHeader")
        for j,(cell,value,width) in enumerate(zip(row.cells,line,widths)):
            cell.width=Inches(width)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if not k or k%2==0:
                node(cell._tc.get_or_add_tcPr(),"shd",fill="DDE7F0" if not k else "F6F8FA")
            p=cell.paragraphs[0]
            p.style="Data cell"
            p.paragraph_format.keep_with_next=not k
            if j and rows[0][0]!="Stage":
                p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            run=p.add_run(value.replace("**",""))
            run.bold=not k or value.startswith("**")
            if not k:
                run.font.size=Pt(10.5)


def build(source, output):
    lines=source.read_text().splitlines()
    doc=Document()
    setup(doc)
    part=notes_part(doc)
    refs={int(k):v for k,v in re.findall(r"^\[\^(\d+)\]: (.+)$",source.read_text(),re.M)}
    used=[]
    pending=[]
    for line in lines+[""]:
        if line.startswith("|"):
            if not re.fullmatch(r"[\s|:-]+",line):
                pending.append([v.strip() for v in line[1:-1].split("|")])
            continue
        if pending:
            table(doc,pending)
            pending=[]
        if not line or line.startswith("[^"):
            continue
        if line.startswith("# "):
            doc.core_properties.title=line[2:]
            doc.add_paragraph(line[2:],style="Title")
            continue
        if line.startswith("## "):
            p=doc.add_heading(line[3:],level=1)
            p.paragraph_format.page_break_before=True
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:],level=2)
            continue
        style="Normal"
        if line.startswith("> "):
            line,style=line[2:],"Caption"
        elif line.startswith("_") and line.endswith("_"):
            line,style=line[1:-1],"Intro"
        p=doc.add_paragraph(style=style)
        for token in re.split(r"(\[\^\d+\]|\*\*[^*]+\*\*)",line):
            if token.startswith("[^"):
                n=int(token[2:-1])
                assert n==len(used)+1
                note(doc,part,p,n,refs[n])
                used.append(n)
            elif token.startswith("**"):
                p.add_run(token[2:-2]).bold=True
            elif token:
                p.add_run(token)
    assert set(used)==set(refs)
    with output.open("xb") as f:
        doc.save(f)


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
