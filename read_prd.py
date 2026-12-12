from pathlib import Path
from docx import Document

folders = [
    Path.home() / "Downloads" / "credora-finance-starter",
    Path.home() / "Downloads" / "credora-restore"
]

for folder in folders:
    for file in folder.rglob("*PRD*"):
        if file.suffix.lower() == ".docx":
            print("\n" + "=" * 80)
            print("FILE:", file)
            print("=" * 80)

            doc = Document(file)

            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    print(text)

            for table in doc.tables:
                print("\n[TABLE]")
                for row in table.rows:
                    print(" | ".join(cell.text.strip() for cell in row.cells))
