import base64
import io
import json
import zipfile
import zlib

import pytest

from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.schemas import AiChatTurnRequest, AiExcelAnalyzeRequest, AiToolDefinition
from app.services.excel_parser import analyze_excel_upload


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _build_docx_bytes(table_rows: list[list[str]] | None = None, paragraphs: list[str] | None = None) -> bytes:
    body = []
    if table_rows:
        tr_xml = "".join(
            "<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row) + "</w:tr>"
            for row in table_rows
        )
        body.append(f"<w:tbl>{tr_xml}</w:tbl>")
    for para in paragraphs or []:
        body.append(f"<w:p><w:r><w:t>{para}</w:t></w:r></w:p>")
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body)}</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_simple_pdf(text_line: str) -> bytes:
    stream = zlib.compress(f"BT /F1 12 Tf ({text_line}) Tj ET".encode("latin-1"))
    return (
        b"%PDF-1.4\n1 0 obj\n<< /Length "
        + str(len(stream)).encode("ascii")
        + b" /Filter /FlateDecode >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n%%EOF\n"
    )


def test_txt_whatsapp_freeform_and_kv_blocks_and_markdown_table() -> None:
    wa_text = (
        "[01/01/27, 9:15 AM] Operator: Diesel refill Rs. 2,500 TN 36 AT 4609 UPI bill 101\n"
        "02/01/2027, 10:30 - Operator: Toll charge 150 TN36AT4609 Cash\n"
    )
    res_wa = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="whatsapp_chat.txt", raw_text=wa_text))
    assert res_wa.detected_module == "expenses"
    assert res_wa.valid_rows == 2
    assert res_wa.rows[0].mapped["expenseDate"] == "2027-01-01"
    assert res_wa.rows[0].mapped["amount"] == 2500
    assert res_wa.rows[0].mapped["vehicleNumber"] == "TN36AT4609"
    assert res_wa.rows[0].mapped["paymentMode"] == "UPI"
    assert res_wa.rows[0].mapped["billNumber"] == "101"

    kv_text = (
        "Vehicle No: TN36AB8461\nBrand: Swaraj\nModel: Nova\nFuel: Diesel\nMeter: 1254\n\n"
        "Vehicle No: TN36AZ5470\nBrand: Ashok Leyland\nModel: Lorry\nFuel: Diesel\n"
    )
    res_kv = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="fleet.txt", file_base64=_b64(kv_text.encode("utf-8"))))
    assert res_kv.detected_module == "vehicles"
    assert res_kv.valid_rows == 2
    assert res_kv.rows[0].mapped["brandName"] == "Swaraj"

    md_table = (
        "| Client Name | Mobile | Address |\n"
        "|---|---|---|\n"
        "| Metro Agro | +91 98765 43210 | Main Road |\n"
    )
    res_md = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="clients.md", file_base64=_b64(md_table.encode("utf-8"))))
    assert res_md.detected_module == "clients"
    assert res_md.valid_rows == 1
    assert res_md.rows[0].mapped["phoneNo"] == "9876543210"


def test_json_docx_and_pdf_extraction_and_scanned_pdf_error() -> None:
    json_bytes = json.dumps(
        [{"Driver Name": "Sample One", "Mobile": "9876500001", "License No": "TN00202000001"}]
    ).encode("utf-8")
    res_j = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="drivers.json", file_base64=_b64(json_bytes)))
    assert res_j.detected_module == "drivers"
    assert res_j.valid_rows == 1

    docx = _build_docx_bytes(
        table_rows=[
            ["Expense Date", "Title", "Amount", "Payment Mode"],
            ["2027-01-01", "Oil Filter", "850", "Cash"],
        ]
    )
    res_dx = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="expenses.docx", file_base64=_b64(docx)))
    assert res_dx.detected_module == "expenses"
    assert res_dx.valid_rows == 1
    assert res_dx.rows[0].mapped["amount"] == 850

    pdf = _build_simple_pdf("2027-01-01 Diesel 2500 TN36AT4609 UPI")
    res_pdf = analyze_excel_upload(AiExcelAnalyzeRequest(file_name="daily.pdf", file_base64=_b64(pdf)))
    assert res_pdf.detected_module == "expenses"
    assert res_pdf.valid_rows == 1
    assert res_pdf.rows[0].mapped["amount"] == 2500

    with pytest.raises(ValueError, match="scanned image"):
        analyze_excel_upload(AiExcelAnalyzeRequest(file_name="scan.pdf", file_base64=_b64(b"%PDF-1.4\n%%EOF")))


def test_inbuilt_solver_handles_text_file_gather_query() -> None:
    lang = normalize_user_query("text file drather data", "auto", "2027-01-01")
    req = AiChatTurnRequest(
        message="text file drather data",
        language="auto",
        reference_date="2027-01-01",
        tenant_id=1,
        user_id=1,
        permitted_tools=[
            AiToolDefinition(
                name="search_expenses",
                description="Expenses",
                is_write=False,
                is_destructive=False,
                menu_key="expenses",
                required_action="View",
                parameters_schema={"type": "object", "properties": {}},
            )
        ],
    )
    ans = try_resolve_inbuilt(req, lang, [])
    assert ans is not None
    assert ans.status == "final_answer"
    assert "Paste Text / Notes" in ans.reply
    assert ans.usage.total_tokens == 0
