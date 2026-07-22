
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

def create_report(filename, prediction, confidence, news):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("TruthLens AI Report", styles["Heading1"]),
        Paragraph(f"Prediction: {prediction}", styles["BodyText"]),
        Paragraph(f"Confidence: {confidence}", styles["BodyText"]),
        Paragraph(f"News:<br/>{news}", styles["BodyText"]),
    ]
    doc.build(story)
