"""Inspect the button widgets in the built PDF.

Browsers will not fire a widget's /A action unless the widget is a real pushbutton with
something to draw, so this checks the four things that decide whether a click does anything:
the /Ff pushbutton bit, an /AP appearance stream, a /DA, and the /A JavaScript action.
"""
import pikepdf

p = pikepdf.open("pdf/paperweight.pdf")
af = p.Root.AcroForm
print("AcroForm keys:", list(af.keys()))
print("NeedAppearances:", af.get("/NeedAppearances"))
dr = af.get("/DR")
print("DR fonts:", list(dr.Font.keys()) if dr and "/Font" in dr else "none")
print()

for a in p.pages[0].obj.Annots:
    d = dict(a)
    if d.get("/FT") != "/Btn":
        continue
    label = str(d.get("/T"))
    ff = d.get("/Ff")
    push = bool(ff is not None and (int(ff) & (1 << 16)))
    ap = "/AP" in a
    da = "/DA" in a
    act = "/A" in a
    act_s = ""
    if act:
        act_s = str(dict(a.A).get("/S"))
    print(f"  {label:<7} Ff={ff} push={push} AP={ap} DA={da} A={act} S={act_s}")
    if ap:
        n = a.AP.N
        print(f"          AP/N is stream: {isinstance(n, pikepdf.Stream)}")
        if isinstance(n, pikepdf.Stream):
            print("          appearance source:", n.read_bytes()[:90])
