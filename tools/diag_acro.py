import inspect
from reportlab.pdfbase.acroform import AcroForm
print([n for n in dir(AcroForm) if not n.startswith('_')])
