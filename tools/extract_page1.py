"""Extract page 1 of the real PDF, keeping the full embedded script and the Format handlers.

Purpose: the 8,090-page file does not render in a headless Chromium, so every browser test on
it was inconclusive. This produces a one-page file carrying the same catalog /OpenAction (which
inlines the weights and the whole kernel) and the same widgets with their /AA /F handlers. If
the run works here, the trigger works; page count is a separate rendering concern.
"""
import pikepdf

src = pikepdf.open("pdf/paperweight.pdf")
out = pikepdf.open("pdf/paperweight.pdf")

# Drop every page but the first. Copying a page between documents needs copy_foreign, which
# this pikepdf build does not expose, so the simplest reliable approach is to delete the
# other 8,089 pages from a second handle on the same file.
del out.pages[1:]
out.save("pdf/paperweight-p1.pdf")
print("wrote pdf/paperweight-p1.pdf")

# report what survived, so a silent drop cannot pass as success
p = pikepdf.open("pdf/paperweight-p1.pdf")
print("pages:", len(p.pages))
print("OpenAction:", p.Root.get("/OpenAction").get("/S") if "/OpenAction" in p.Root else "MISSING")
script = p.Root.OpenAction.JS
print("script bytes:", len(script.read_bytes()))
n_fields = len(p.Root.AcroForm.Fields) if "/AcroForm" in p.Root else 0
print("acroform fields:", n_fields)
for a in p.pages[0].obj.get("/Annots", []):
    has_f = "/AA" in a and "/F" in a.AA
    print("  %-12s AA/F=%s" % (str(a.get("/T")), has_f))
